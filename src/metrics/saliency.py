from typing import Any, Callable, Optional

import jax.numpy as jnp
import torch

from ..dataset_loaders.saliency import (
    BaseSaliencyDatasetLoader,
    SaliencyMIT1003TorchDatasetLoader,
)
from ..utils.common_enums import BackendEnum
from .base import BaseMetricCalculator, BaseSaliencyMetric


class AUC_Judd(BaseSaliencyMetric):
    """AUC ROC entre celdas fijadas y no fijadas del mapa predicho.

    Se calcula con rangos promediados (Mann-Whitney), de modo que los empates
    cuentan 0.5: un mapa constante da exactamente 0.5 en cualquier imagen.
    """

    name: str = "saliency_auc_judd"

    def __init__(self, backend: BackendEnum):
        super().__init__(backend)

    def _calculate_torch(
        self,
        pred_map: torch.Tensor,
        ground_truth_saliency_map: torch.Tensor,
        ground_truth_fixation_map: torch.Tensor,
    ) -> torch.Tensor:
        scores = pred_map.flatten().to(torch.float64)
        fixations = (ground_truth_fixation_map.flatten() > 0).to(device=pred_map.device)
        num_fixations = fixations.sum().to(torch.float64)
        num_non_fix = fixations.numel() - num_fixations
        if num_fixations <= 0 or num_non_fix <= 0:
            return torch.tensor(float("nan"), device=pred_map.device, dtype=torch.float)

        order = torch.argsort(scores)
        _, inverse, counts = torch.unique_consecutive(
            scores[order], return_inverse=True, return_counts=True
        )
        ends = torch.cumsum(counts, dim=0).to(torch.float64)
        average_ranks = (ends - counts.to(torch.float64) + 1 + ends) / 2
        ranks = torch.empty_like(scores)
        ranks[order] = average_ranks[inverse]
        rank_sum = ranks[fixations].sum()
        auc = (rank_sum - num_fixations * (num_fixations + 1) / 2) / (
            num_fixations * num_non_fix
        )
        return auc.to(torch.float)

    def _calculate_jax(
        self,
        pred_map: jnp.ndarray,
        ground_truth_saliency_map: jnp.ndarray,
        ground_truth_fixation_map: jnp.ndarray,
    ) -> jnp.ndarray:
        scores = jnp.asarray(pred_map).reshape(-1).astype(jnp.float32)
        fixations = jnp.asarray(ground_truth_fixation_map).reshape(-1) > 0
        num_fixations = float(fixations.sum())
        num_non_fix = float(fixations.size) - num_fixations
        if num_fixations <= 0 or num_non_fix <= 0:
            return jnp.array(float("nan"))

        order = jnp.argsort(scores)
        _, inverse, counts = jnp.unique(
            scores[order], return_inverse=True, return_counts=True
        )
        ends = jnp.cumsum(counts).astype(jnp.float32)
        average_ranks = (ends - counts + 1 + ends) / 2
        ranks = jnp.empty_like(scores).at[order].set(average_ranks[inverse.reshape(-1)])
        rank_sum = ranks[fixations].sum()
        return (rank_sum - num_fixations * (num_fixations + 1) / 2) / (
            num_fixations * num_non_fix
        )


class PearsonCorrelationCoefficient(BaseSaliencyMetric):
    name: str = "saliency_pearson_correlation_coefficient"

    def __init__(self, backend: BackendEnum):
        super().__init__(backend)
        self._EPS: float = 1e-8

    def _calculate_torch(
        self,
        pred_map: torch.Tensor,
        ground_truth_saliency_map: torch.Tensor,
        ground_truth_fixation_map: torch.Tensor,
    ) -> torch.Tensor:
        # Squeeze any extra dimensions to ensure 2D maps
        if pred_map.dim() > 2:
            pred_map = pred_map.squeeze()
        if ground_truth_saliency_map.dim() > 2:
            ground_truth_saliency_map = ground_truth_saliency_map.squeeze()

        x = pred_map.flatten().to(torch.float)
        y = ground_truth_saliency_map.flatten().to(
            device=pred_map.device,
            dtype=torch.float,
        )

        x_centered = x - x.mean()
        y_centered = y - y.mean()
        denom = torch.sqrt((x_centered**2).sum()) * torch.sqrt((y_centered**2).sum())

        if denom <= self._EPS:
            return torch.tensor(float("nan"), device=pred_map.device, dtype=torch.float)
        result = (x_centered * y_centered).sum() / denom
        return result

    def _calculate_jax(
        self,
        pred_map: jnp.ndarray,
        ground_truth_saliency_map: jnp.ndarray,
        ground_truth_fixation_map: jnp.ndarray,
    ) -> jnp.ndarray:
        x = jnp.asarray(pred_map).reshape(-1).astype(jnp.float32)
        y = jnp.asarray(ground_truth_saliency_map).reshape(-1).astype(jnp.float32)
        x_centered = x - x.mean()
        y_centered = y - y.mean()
        denom = jnp.sqrt((x_centered**2).sum()) * jnp.sqrt((y_centered**2).sum())
        if float(denom) <= self._EPS:
            return jnp.array(float("nan"))
        return (x_centered * y_centered).sum() / denom


class SaliencyMetricsCalculator(BaseMetricCalculator):
    name: str = "SaliencyMetricsCalculator"

    def __init__(
        self,
        backend: BackendEnum,
        metrics: Optional[list[BaseSaliencyMetric]] = None,
        dataset_path: Optional[str] = None,
        batch_size: int = 32,
        num_workers: int = 2,
    ):
        self._metrics: list[BaseSaliencyMetric] = metrics or [
            AUC_Judd(backend),
            PearsonCorrelationCoefficient(backend),
        ]
        self._backend = backend
        self._return_saliency = True
        self._dataset_path = dataset_path
        self._batch_size = batch_size
        self._num_workers = num_workers

    def get_dataset_loader(
        self, transform: Optional[Callable[[Any], Any]] = None
    ) -> BaseSaliencyDatasetLoader:
        """Carga dataset y metadatos necesarios (responsabilidad local).

        El loader es Torch para todos los backends: la ingesta es I/O y el
        adaptador (p.ej. el JAX) convierte los tensores torch a su backend en
        el `forward`.
        """
        # JAX es multi-thread; el fork de DataLoader (num_workers>0) puede
        # provocar deadlocks. Para JAX deshabilitamos workers paralelos.
        num_workers = 0 if self._backend == BackendEnum.JAX else self._num_workers
        match self._backend:
            case BackendEnum.TORCH | BackendEnum.JAX:
                return SaliencyMIT1003TorchDatasetLoader(
                    batch_size=self._batch_size,
                    shuffle=False,
                    num_workers=num_workers,
                    transform=transform,
                    dataset_path=self._dataset_path,
                )
            case _:
                raise ValueError(f"Backend {self._backend} not supported")

    def process_batch(self, batch: Any, model: Any) -> dict[str, Any]:
        """
        Para saliency, hacemos forward solo del stimulus (batch[0]).
        El batch completo (stimulus, saliency_gt, fixation_gt) se usa luego en calculate().
        """
        stimulus = batch[0]
        batch_results = model.forward(
            stimulus,
            return_features=self._return_features,
            return_saliency=self._return_saliency,
        )
        return batch_results
