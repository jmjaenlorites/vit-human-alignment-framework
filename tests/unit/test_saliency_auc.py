import jax.numpy as jnp
import numpy as np
import pytest
import torch
from scipy.stats import rankdata

from src.metrics.saliency import AUC_Judd
from src.utils.common_enums import BackendEnum


def _reference_auc(scores: np.ndarray, fixations: np.ndarray) -> float:
    positives = fixations.ravel() > 0
    ranks = rankdata(scores.ravel())
    n_pos = positives.sum()
    n_neg = positives.size - n_pos
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _both_backends(pred: np.ndarray, fix: np.ndarray) -> tuple[float, float]:
    torch_auc = AUC_Judd(BackendEnum.TORCH)._calculate_torch(
        torch.tensor(pred), None, torch.tensor(fix)
    )
    jax_auc = AUC_Judd(BackendEnum.JAX)._calculate_jax(jnp.array(pred), None, jnp.array(fix))
    return float(torch_auc), float(jax_auc)


@pytest.fixture
def fixation_map() -> np.ndarray:
    fix = np.zeros((14, 14), dtype=np.float32)
    fix[2, 3] = fix[7, 7] = fix[12, 1] = fix[5, 10] = 1.0
    return fix


def test_constant_map_scores_exactly_one_half(fixation_map: np.ndarray) -> None:
    pred = np.ones_like(fixation_map)
    assert _both_backends(pred, fixation_map) == pytest.approx((0.5, 0.5))


def test_perfect_and_reversed_rankings(fixation_map: np.ndarray) -> None:
    perfect = fixation_map + 0.01 * np.random.default_rng(0).random(fixation_map.shape)
    perfect = perfect.astype(np.float32)
    assert _both_backends(perfect, fixation_map) == pytest.approx((1.0, 1.0))
    assert _both_backends(-perfect, fixation_map) == pytest.approx((0.0, 0.0))


def test_partial_ties_match_rank_based_reference(fixation_map: np.ndarray) -> None:
    pred = np.round(np.random.default_rng(1).random(fixation_map.shape), 1).astype(np.float32)
    expected = _reference_auc(pred, fixation_map)
    assert _both_backends(pred, fixation_map) == pytest.approx((expected, expected), abs=1e-6)


def test_map_without_fixations_is_nan() -> None:
    pred = np.random.default_rng(2).random((4, 4)).astype(np.float32)
    torch_auc, jax_auc = _both_backends(pred, np.zeros((4, 4), dtype=np.float32))
    assert np.isnan(torch_auc) and np.isnan(jax_auc)
