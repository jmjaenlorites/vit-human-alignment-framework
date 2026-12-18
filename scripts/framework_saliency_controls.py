#!/usr/bin/env python3
"""Saliency controls for the paper: rescoring, common evaluation grid and shuffled AUC.

For every checkpoint (plus the random ViT and the centre prior) and every block, this
script computes on MIT1003:

- ``auc_native``: AUC-Judd on the model's own patch grid with the current metric code,
  to check the stored case-study results;
- ``auc_common``: AUC on a common 32x32 grid, where saliency maps are resampled to the
  grid and a cell is positive if it holds fixation mass;
- ``sauc_common``: shuffled AUC on the same grid, with positives weighted by their
  fixation counts and negatives given by the fixation counts of ten other images, so
  that a pure centre bias scores about 0.5;
- ``positive_fraction_native`` / ``positive_fraction_common``: share of grid cells that
  count as fixated on the model's own grid (as scored by the metric) and on the common grid.

``matched-crop`` variants evaluate AugReg 384 and CLIP with the 0.9 centre crop of the
other 224px checkpoints, so every model sees the same image support.

Per-image common-grid scores are saved, and a paired bootstrap over images gives 95%
intervals for the best (re-selected in every replicate) and final blocks and for the
differences listed in ``CONTRASTS``. ``--skip-models`` recomputes only the intervals.

Usage: PYTHONPATH=. uv run python scripts/framework_saliency_controls.py [--mit1003-path PATH]
    [--skip-models]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
import torchvision
from scipy.stats import rankdata

from src.dataset_loaders.saliency import SaliencyMIT1003TorchDatasetLoader
from src.metrics.saliency import AUC_Judd
from src.models.resolver import resolve_model
from src.models.saliency_baseline import SaliencyBaselineModelAdapter
from src.utils.common_enums import BackendEnum


COMMON_GRID = 32
SHUFFLE_OTHERS = 10
# A cell counts as fixated when it holds more than a negligible share of a fixation.
POSITIVE_MASS = 0.05
SEED = 20260611
MODELS = [
    "timm::vit_base_patch16_224.augreg_in1k",
    "timm::vit_base_patch16_224.mae",
    "timm::vit_base_patch16_224.dino",
    "timm::vit_base_patch16_clip_224.laion2b_ft_in1k",
    "timm::vit_base_patch16_224.augreg_in21k",
    "timm::vit_base_patch16_384.augreg_in1k",
    "timm-random::vit_base_patch16_224",
]
MATCHED_CROP_MODELS = {
    "timm::vit_base_patch16_384.augreg_in1k",
    "timm::vit_base_patch16_clip_224.laion2b_ft_in1k",
}
MATCHED_CROP_PCT = 0.9
MATCHED = " (matched 0.9 crop)"
N_BOOTSTRAPS = 2000
DINO = "timm::vit_base_patch16_224.dino"
IN1K = "timm::vit_base_patch16_224.augreg_in1k"
CONTRASTS = [
    ("timm::vit_base_patch16_clip_224.laion2b_ft_in1k", DINO),
    ("timm::vit_base_patch16_384.augreg_in1k", DINO),
    ("timm::vit_base_patch16_clip_224.laion2b_ft_in1k", "timm::vit_base_patch16_384.augreg_in1k"),
    ("timm::vit_base_patch16_224.augreg_in21k", IN1K),
    ("timm::vit_base_patch16_384.augreg_in1k" + MATCHED, IN1K),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--mit1003-path",
        default="../ViT-saliency-alignment/FixaTons_repo/Datasets/MIT1003",
    )
    parser.add_argument("--case-results", type=Path, default=Path("results-framework-case-study-v2.csv"))
    parser.add_argument("--baseline-results", type=Path, default=Path("results-framework-baselines-seed0-v3.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/framework_paper/tables"))
    parser.add_argument("--skip-models", action="store_true")
    return parser.parse_args()


def rank_auc(positive_scores: np.ndarray, negative_scores: np.ndarray) -> float:
    if len(positive_scores) == 0 or len(negative_scores) == 0:
        return float("nan")
    ranks = rankdata(np.concatenate([positive_scores, negative_scores]))
    n_pos, n_neg = len(positive_scores), len(negative_scores)
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def weighted_auc(
    positive_scores: np.ndarray,
    positive_weights: np.ndarray,
    negative_scores: np.ndarray,
    negative_weights: np.ndarray,
) -> float:
    """AUC with weighted positives and negatives; tied scores count one half."""
    if positive_weights.sum() <= 0 or negative_weights.sum() <= 0:
        return float("nan")
    order = np.argsort(negative_scores)
    sorted_scores = negative_scores[order]
    cumulative = np.concatenate([[0.0], np.cumsum(negative_weights[order])])
    below = cumulative[np.searchsorted(sorted_scores, positive_scores, side="left")]
    up_to = cumulative[np.searchsorted(sorted_scores, positive_scores, side="right")]
    wins = below + 0.5 * (up_to - below)
    return float((positive_weights * wins).sum() / (positive_weights.sum() * cumulative[-1]))


def matched_crop_transform(model) -> torchvision.transforms.Compose:
    config = timm.data.resolve_data_config({}, model=model.model)
    config["crop_pct"] = MATCHED_CROP_PCT
    return timm.data.create_transform(**config, is_training=False)


def evaluate(
    name: str, model, transform, path: str, shuffle_partners: list[np.ndarray]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric = AUC_Judd(BackendEnum.TORCH)
    loader = SaliencyMIT1003TorchDatasetLoader(
        batch_size=8, shuffle=False, num_workers=0, transform=transform, dataset_path=path
    )
    native: list[list[float]] = []
    common_maps: list[list[np.ndarray]] = []
    fixation_counts: list[np.ndarray] = []
    native_positive_fraction: list[float] = []
    with torch.no_grad():
        for stimulus, _saliency, fixation in loader.get_iterator():
            maps = model.forward(stimulus, return_features=False, return_saliency=True)["saliency"]
            if not native:
                native = [[] for _ in maps]
                common_maps = [[] for _ in maps]
            fix_native = torchvision.transforms.Resize(maps[0].shape[-2:])(fixation)
            native_positive_fraction.extend((fix_native[:, 0] > 0).float().mean(dim=(1, 2)).tolist())
            # Fixation mass per cell: resizing blurs single-pixel fixations but keeps
            # their total intensity, so the pooled sum is proportional to fixation counts.
            cell_pixels = fixation.shape[-2] * fixation.shape[-1] / COMMON_GRID**2
            mass = F.adaptive_avg_pool2d(fixation[:, :1].float(), (COMMON_GRID, COMMON_GRID))
            fixation_counts.extend((mass[:, 0] * cell_pixels).numpy())
            for layer, layer_maps in enumerate(maps):
                layer_maps = layer_maps.float().cpu()
                resized = F.interpolate(
                    layer_maps.unsqueeze(1), size=(COMMON_GRID, COMMON_GRID),
                    mode="bilinear", align_corners=False,
                ).squeeze(1)
                for i in range(layer_maps.shape[0]):
                    native[layer].append(float(metric._calculate_torch(layer_maps[i], None, fix_native[i])))
                    common_maps[layer].append(resized[i].numpy().ravel())
    flat_counts = [count.ravel() for count in fixation_counts]
    records, per_image = [], []
    for layer in range(len(native)):
        auc_common, sauc_common = [], []
        for i, (saliency, counts) in enumerate(zip(common_maps[layer], flat_counts)):
            positives = counts > POSITIVE_MASS
            auc_common.append(rank_auc(saliency[positives], saliency[~positives]))
            # Shuffled AUC: negatives are the fixations of other images, counted per cell.
            other_counts = np.sum([flat_counts[j] for j in shuffle_partners[i]], axis=0)
            sauc_common.append(weighted_auc(saliency, counts, saliency, other_counts))
        records.append(
            {
                "model_name": name,
                "layer_index": layer,
                "auc_native": float(np.nanmean(native[layer])),
                "auc_common": float(np.nanmean(auc_common)),
                "sauc_common": float(np.nanmean(sauc_common)),
                "positive_fraction_native": float(np.mean(native_positive_fraction)),
                "positive_fraction_common": float(np.mean([np.mean(c > POSITIVE_MASS) for c in flat_counts])),
                "n_images": len(flat_counts),
            }
        )
        per_image.append(
            pd.DataFrame(
                {
                    "model_name": name,
                    "layer_index": layer,
                    "image_index": np.arange(len(flat_counts)),
                    "auc_common": auc_common,
                    "sauc_common": sauc_common,
                }
            )
        )
    return pd.DataFrame(records), pd.concat(per_image, ignore_index=True)


def bootstrap_intervals(per_image: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Paired bootstrap over images for best/final blocks and for ``CONTRASTS``."""
    rng = np.random.default_rng(seed)
    scores = {
        (metric, name): group.pivot(index="image_index", columns="layer_index", values=metric)
        .sort_index()
        .to_numpy()
        for metric in ("auc_common", "sauc_common")
        for name, group in per_image.groupby("model_name")
    }
    n_images = per_image.image_index.nunique()
    samples = rng.integers(0, n_images, (N_BOOTSTRAPS, n_images))

    def summaries(values: np.ndarray) -> dict[str, np.ndarray]:
        layer_means = np.stack([np.nanmean(values[idx], axis=0) for idx in samples])
        observed = np.nanmean(values, axis=0)
        return {
            "best": (np.nanmax(observed), np.nanmax(layer_means, axis=1)),
            "final": (observed[-1], layer_means[:, -1]),
        }

    boot = {key: summaries(values) for key, values in scores.items()}
    records = []
    for (metric, name), rules in boot.items():
        for rule, (point, replicates) in rules.items():
            records.append(
                {"metric": metric, "rule": rule, "model_name": name, "reference_model": "",
                 "score": point, "ci_lower": np.percentile(replicates, 2.5),
                 "ci_upper": np.percentile(replicates, 97.5)}
            )
    for metric in ("auc_common", "sauc_common"):
        for name, reference in CONTRASTS:
            for rule in ("best", "final"):
                point_a, rep_a = boot[(metric, name)][rule]
                point_b, rep_b = boot[(metric, reference)][rule]
                delta = rep_a - rep_b
                records.append(
                    {"metric": metric, "rule": rule, "model_name": name,
                     "reference_model": reference, "score": point_a - point_b,
                     "ci_lower": np.percentile(delta, 2.5),
                     "ci_upper": np.percentile(delta, 97.5)}
                )
    frame = pd.DataFrame(records)
    frame["n_bootstraps"] = N_BOOTSTRAPS
    return frame


def stored_scores(paths: list[Path]) -> dict[str, list[float]]:
    stored = {}
    for path in paths:
        frame = pd.read_csv(path)
        rows = frame[frame.experiment_id.str.startswith("saliency-auc-judd")]
        for _, row in rows.iterrows():
            stored[row.model_name] = json.loads(row.result)
    return stored


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_image_path = args.output_dir / "framework_saliency_controls_per_image.csv.gz"
    if not args.skip_models:
        run_models(args, per_image_path)
    intervals = bootstrap_intervals(pd.read_csv(per_image_path))
    intervals.to_csv(args.output_dir / "framework_saliency_controls_ci.csv", index=False)
    print(intervals.round(3).to_string(index=False))
    return 0


def run_models(args: argparse.Namespace, per_image_path: Path) -> None:
    rng = np.random.default_rng(SEED)
    n_images = len(list((Path(args.mit1003_path) / "STIMULI").iterdir()))
    shuffle_partners = [
        rng.choice(np.delete(np.arange(n_images), i), SHUFFLE_OTHERS, replace=False) for i in range(n_images)
    ]
    frames, per_image = [], []
    for name in MODELS:
        model = resolve_model(name)
        variants = [(name, model.transform)]
        if name in MATCHED_CROP_MODELS:
            variants.append((name + MATCHED, matched_crop_transform(model)))
        for label, transform in variants:
            frame, images = evaluate(label, model, transform, args.mit1003_path, shuffle_partners)
            frames.append(frame)
            per_image.append(images)
            print(frame.round(4).to_string(index=False), flush=True)
    prior = SaliencyBaselineModelAdapter("center-gaussian", {})
    frame, images = evaluate("saliency-baseline::center-gaussian", prior, prior.transform,
                             args.mit1003_path, shuffle_partners)
    frames.append(frame.head(1))
    per_image.append(images[images.layer_index == 0])
    result = pd.concat(frames, ignore_index=True)
    pd.concat(per_image, ignore_index=True).to_csv(per_image_path, index=False)

    stored = stored_scores([args.case_results, args.baseline_results])
    result["auc_stored"] = [
        stored.get(row.model_name, [np.nan] * 64)[row.layer_index] for row in result.itertuples()
    ]
    result.to_csv(args.output_dir / "framework_saliency_controls.csv", index=False)
    checked = result.dropna(subset=["auc_stored"])
    print(f"max |native - stored| AUC over {len(checked)} model-layers: "
          f"{(checked.auc_native - checked.auc_stored).abs().max():.2e}")


if __name__ == "__main__":
    raise SystemExit(main())
