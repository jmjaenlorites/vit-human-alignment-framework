#!/usr/bin/env python3
"""Saliency controls for the paper: rescoring, common evaluation grid and shuffled AUC.

For every checkpoint (plus the random ViT and the centre prior) and every block, this
script computes on MIT1003:

- ``auc_native``: AUC-Judd on the model's own patch grid with the current metric code,
  to check the stored case-study results;
- ``auc_common``: AUC on a common 32x32 grid, with fixation maps and saliency maps
  resampled to the same grid for every model;
- ``sauc_common``: shuffled AUC on the same grid, whose negatives are the fixated cells
  of ten other images, so a pure centre bias scores about 0.5.

A ``matched-crop`` variant evaluates AugReg 384 with the 0.9 centre crop of the 224px
checkpoints, so both resolutions see the same image support.

Usage: PYTHONPATH=. uv run python scripts/framework_saliency_controls.py [--mit1003-path PATH]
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
MATCHED_CROP_MODEL = "timm::vit_base_patch16_384.augreg_in1k"
MATCHED_CROP_PCT = 0.9


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--mit1003-path",
        default="../ViT-saliency-alignment/FixaTons_repo/Datasets/MIT1003",
    )
    parser.add_argument("--case-results", type=Path, default=Path("results-framework-case-study-v2.csv"))
    parser.add_argument("--baseline-results", type=Path, default=Path("results-framework-baselines-seed0-v3.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/framework_paper/tables"))
    return parser.parse_args()


def rank_auc(positive_scores: np.ndarray, negative_scores: np.ndarray) -> float:
    if len(positive_scores) == 0 or len(negative_scores) == 0:
        return float("nan")
    ranks = rankdata(np.concatenate([positive_scores, negative_scores]))
    n_pos, n_neg = len(positive_scores), len(negative_scores)
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def matched_crop_transform(model) -> torchvision.transforms.Compose:
    config = timm.data.resolve_data_config({}, model=model.model)
    config["crop_pct"] = MATCHED_CROP_PCT
    return timm.data.create_transform(**config, is_training=False)


def evaluate(name: str, model, transform, path: str, shuffle_partners: list[np.ndarray]) -> pd.DataFrame:
    metric = AUC_Judd(BackendEnum.TORCH)
    loader = SaliencyMIT1003TorchDatasetLoader(
        batch_size=8, shuffle=False, num_workers=0, transform=transform, dataset_path=path
    )
    native: list[list[float]] = []
    common_maps: list[list[np.ndarray]] = []
    common_fix: list[np.ndarray] = []
    with torch.no_grad():
        for stimulus, _saliency, fixation in loader.get_iterator():
            maps = model.forward(stimulus, return_features=False, return_saliency=True)["saliency"]
            if not native:
                native = [[] for _ in maps]
                common_maps = [[] for _ in maps]
            fix_native = torchvision.transforms.Resize(maps[0].shape[-2:])(fixation)
            fix_common = torchvision.transforms.Resize((COMMON_GRID, COMMON_GRID))(fixation)
            common_fix.extend((fix_common[:, 0] > 0).numpy())
            for layer, layer_maps in enumerate(maps):
                layer_maps = layer_maps.float().cpu()
                resized = F.interpolate(
                    layer_maps.unsqueeze(1), size=(COMMON_GRID, COMMON_GRID),
                    mode="bilinear", align_corners=False,
                ).squeeze(1)
                for i in range(layer_maps.shape[0]):
                    native[layer].append(float(metric._calculate_torch(layer_maps[i], None, fix_native[i])))
                    common_maps[layer].append(resized[i].numpy())
    records = []
    for layer in range(len(native)):
        auc_common, sauc_common = [], []
        for i, (saliency, positives) in enumerate(zip(common_maps[layer], common_fix)):
            auc_common.append(rank_auc(saliency[positives], saliency[~positives]))
            others = np.zeros_like(positives)
            for j in shuffle_partners[i]:
                others |= common_fix[j]
            # Standard shuffled AUC: negatives are other images' fixated cells, even if
            # the same cell is also fixated here (shared cells then count as ties).
            sauc_common.append(rank_auc(saliency[positives], saliency[others]))
        records.append(
            {
                "model_name": name,
                "layer_index": layer,
                "auc_native": float(np.nanmean(native[layer])),
                "auc_common": float(np.nanmean(auc_common)),
                "sauc_common": float(np.nanmean(sauc_common)),
                "n_images": len(common_fix),
            }
        )
    return pd.DataFrame(records)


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
    rng = np.random.default_rng(SEED)
    n_images = len(list((Path(args.mit1003_path) / "STIMULI").iterdir()))
    shuffle_partners = [
        rng.choice(np.delete(np.arange(n_images), i), SHUFFLE_OTHERS, replace=False) for i in range(n_images)
    ]
    frames = []
    for name in MODELS:
        model = resolve_model(name)
        frames.append(evaluate(name, model, model.transform, args.mit1003_path, shuffle_partners))
        if name == MATCHED_CROP_MODEL:
            frame = evaluate(name, model, matched_crop_transform(model), args.mit1003_path, shuffle_partners)
            frames.append(frame.assign(model_name=f"{name} (matched 0.9 crop)"))
        print(frames[-1].round(4).to_string(index=False), flush=True)
    prior = SaliencyBaselineModelAdapter("center-gaussian", {})
    frames.append(evaluate("saliency-baseline::center-gaussian", prior, prior.transform,
                           args.mit1003_path, shuffle_partners).head(1))
    result = pd.concat(frames, ignore_index=True)

    stored = stored_scores([args.case_results, args.baseline_results])
    result["auc_stored"] = [
        stored.get(row.model_name, [np.nan] * 64)[row.layer_index] for row in result.itertuples()
    ]
    result.to_csv(args.output_dir / "framework_saliency_controls.csv", index=False)
    checked = result.dropna(subset=["auc_stored"])
    print(f"max |native - stored| AUC over {len(checked)} model-layers: "
          f"{(checked.auc_native - checked.auc_stored).abs().max():.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
