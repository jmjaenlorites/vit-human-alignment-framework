#!/usr/bin/env python3
"""Held-out layer selection and reference-grouped TID2013 intervals from unit sidecars.

1. Split-half layer selection: the best layer is chosen on a random half of the units
   and scored, together with the final layer, on the other half (TID2013 splits keep
   the 120 distortions of each reference image together).
2. TID2013 final-layer scores and contrasts with a bootstrap that resamples the 25
   reference images instead of individual distorted-reference pairs.

Usage: uv run python scripts/framework_layer_selection_checks.py \\
    [--unit-dir unit-results-framework-case-study-v2] [--output-dir outputs/framework_paper/tables]
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


DEFAULT_SEED = 20260611
N_SPLITS = 200
N_BOOTSTRAPS = 2000
# TID2013 lists the 120 distorted versions (24 types x 5 levels) of each reference in turn.
TID_PAIRS_PER_REFERENCE = 120
TID_EXPERIMENT = "tid-spearman-mos"
TESTS = [
    "saliency-auc-judd",
    TID_EXPERIMENT,
    "nights-preference-accuracy",
    "levels-between-class",
    "levels-class-border",
    "levels-within-class",
]
REFERENCE_MODEL = "timm::vit_base_patch16_224.augreg_in1k"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--unit-dir", type=Path, default=Path("unit-results-framework-case-study-v2"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/framework_paper/tables"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def load_run(path: Path) -> tuple[str, np.ndarray, np.ndarray]:
    frame = pd.read_csv(path)
    values = (
        frame.pivot(index="unit_index", columns="layer_index", values="unit_value")
        .sort_index()
        .to_numpy(dtype=float)
    )
    human = frame[frame.layer_index == frame.layer_index.min()].sort_values("unit_index")
    return str(frame.model_name.iloc[0]), values, human.human_value.to_numpy()


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def layer_scores(test: str, values: np.ndarray, human: np.ndarray, idx: np.ndarray) -> np.ndarray:
    if test == TID_EXPERIMENT:
        mos = human.astype(float)
        return np.array([spearman(values[idx, layer], mos[idx]) for layer in range(values.shape[1])])
    return np.nanmean(values[idx], axis=0)


def heldout_selection(unit_dir: Path, rng: np.random.Generator) -> pd.DataFrame:
    records = []
    for test in TESTS:
        for path in sorted(unit_dir.glob(f"*__{test}__*.csv")):
            model, values, human = load_run(path)
            n_units, final = values.shape[0], values.shape[1] - 1
            references = np.arange(n_units) // TID_PAIRS_PER_REFERENCE
            gains, chosen = [], []
            for _ in range(N_SPLITS):
                if test == TID_EXPERIMENT:
                    n_references = references.max() + 1
                    calibration = np.isin(references, rng.permutation(n_references)[: n_references // 2])
                else:
                    calibration = np.zeros(n_units, dtype=bool)
                    calibration[rng.permutation(n_units)[: n_units // 2]] = True
                selected = int(np.nanargmax(layer_scores(test, values, human, np.where(calibration)[0])))
                heldout = layer_scores(test, values, human, np.where(~calibration)[0])
                gains.append(heldout[selected] - heldout[final])
                chosen.append(selected)
            full = layer_scores(test, values, human, np.arange(n_units))
            modal_layer, modal_count = Counter(chosen).most_common(1)[0]
            records.append(
                {
                    "experiment_id": test,
                    "model_name": model,
                    "full_best_layer": int(np.nanargmax(full)),
                    "full_best_minus_final": float(np.nanmax(full) - full[final]),
                    "heldout_gain_mean": float(np.mean(gains)),
                    "heldout_gain_ci_lower": float(np.percentile(gains, 2.5)),
                    "heldout_gain_ci_upper": float(np.percentile(gains, 97.5)),
                    "modal_selected_layer": int(modal_layer),
                    "modal_selected_fraction": modal_count / N_SPLITS,
                    "n_splits": N_SPLITS,
                }
            )
    return pd.DataFrame(records)


def tid_reference_bootstrap(unit_dir: Path, rng: np.random.Generator) -> pd.DataFrame:
    runs = {}
    for path in sorted(unit_dir.glob(f"*__{TID_EXPERIMENT}__*.csv")):
        model, values, human = load_run(path)
        runs[model] = (values[:, -1], human.astype(float))
    references = np.arange(len(next(iter(runs.values()))[1])) // TID_PAIRS_PER_REFERENCE
    members = [np.where(references == ref)[0] for ref in range(references.max() + 1)]
    samples = [
        np.concatenate([members[ref] for ref in rng.integers(0, len(members), len(members))])
        for _ in range(N_BOOTSTRAPS)
    ]
    scores = {
        model: np.array([spearman(final[idx], mos[idx]) for idx in samples])
        for model, (final, mos) in runs.items()
    }
    records = []
    for model, (final, mos) in runs.items():
        delta = scores[model] - scores[REFERENCE_MODEL]
        records.append(
            {
                "model_name": model,
                "final_score": spearman(final, mos),
                "final_ci_lower": float(np.percentile(scores[model], 2.5)),
                "final_ci_upper": float(np.percentile(scores[model], 97.5)),
                "delta_vs_reference": spearman(final, mos) - spearman(*runs[REFERENCE_MODEL]),
                "delta_ci_lower": float(np.percentile(delta, 2.5)),
                "delta_ci_upper": float(np.percentile(delta, 97.5)),
                "resampling_unit": "reference image (25)",
                "n_bootstraps": N_BOOTSTRAPS,
            }
        )
    return pd.DataFrame(records)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    heldout = heldout_selection(args.unit_dir, rng)
    heldout.to_csv(args.output_dir / "framework_layer_selection_heldout.csv", index=False)
    tid = tid_reference_bootstrap(args.unit_dir, rng)
    tid.to_csv(args.output_dir / "framework_tid_reference_bootstrap.csv", index=False)
    print(heldout.round(3).to_string(index=False))
    print(tid.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
