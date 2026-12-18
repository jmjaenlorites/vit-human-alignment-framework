#!/usr/bin/env python3
"""Held-out layer selection and reference-grouped TID2013 intervals from unit sidecars.

1. Split-half layer selection: the best layer is chosen on a random half of the units
   and scored, together with the final layer, on the other half (TID2013 splits keep
   the 120 distortions of each reference image together).
   The mean ranks of Table 5 are also recomputed with the block selected on the
   calibration half and scored on the held-out half, using the same split for all models.
2. TID2013 best- and final-layer scores and contrasts with a bootstrap that resamples the
   25 reference images instead of individual distorted-reference pairs (best block
   re-selected in each replicate).
3. Bootstrap uncertainty of the mean ranks of Table 5 (best block re-selected in each
   replicate, final block), with and without the three LEVELS splits.
4. Optional: NIGHTS accuracy on the official test split, given the dataset metadata
   (``data.csv`` with a ``split`` column, in the same row order as the evaluation).
5. Optional: TID2013 reference groups read from a metadata table (``Reference``/``MOS``
   or ``ref_name``/``mos`` columns, in evaluation order) instead of the row-order rule;
   the MOS column must match the sidecars.

Usage: uv run python scripts/framework_layer_selection_checks.py \\
    [--unit-dir unit-results-framework-case-study-v2] [--output-dir outputs/framework_paper/tables]
    [--nights-metadata /path/to/nights/data.csv] [--tid-metadata /path/to/tid/image_pairs_mos.csv]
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
N_RANK_BOOTSTRAPS = 500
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
LEVELS_TESTS = {"levels-between-class", "levels-class-border", "levels-within-class"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--unit-dir", type=Path, default=Path("unit-results-framework-case-study-v2"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/framework_paper/tables"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--nights-metadata", type=Path)
    parser.add_argument("--tid-metadata", type=Path)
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


def tid_reference_groups(n_units: int, human: np.ndarray, metadata_path: Path | None) -> np.ndarray:
    """Reference image of each TID2013 pair, from metadata or from the row-order rule."""
    if metadata_path is None:
        return np.arange(n_units) // TID_PAIRS_PER_REFERENCE
    metadata = pd.read_csv(metadata_path)
    reference = metadata["Reference" if "Reference" in metadata else "ref_name"].str.lower()
    mos = metadata["MOS" if "MOS" in metadata else "mos"].to_numpy(dtype=float)
    if len(mos) != n_units or not np.allclose(mos, human.astype(float)):
        raise ValueError(f"{metadata_path}: TID2013 metadata order does not match the sidecars")
    groups = pd.factorize(reference)[0]
    rule = np.arange(n_units) // TID_PAIRS_PER_REFERENCE
    print(f"TID2013 reference groups from metadata; equal to row-order rule: {np.array_equal(groups, rule)}")
    return groups


def layer_scores(test: str, values: np.ndarray, human: np.ndarray, idx: np.ndarray) -> np.ndarray:
    if test == TID_EXPERIMENT:
        mos = human.astype(float)
        return np.array([spearman(values[idx, layer], mos[idx]) for layer in range(values.shape[1])])
    return np.nanmean(values[idx], axis=0)


def calibration_half(test: str, n_units: int, references: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if test == TID_EXPERIMENT:
        n_references = references.max() + 1
        return np.isin(references, rng.permutation(n_references)[: n_references // 2])
    calibration = np.zeros(n_units, dtype=bool)
    calibration[rng.permutation(n_units)[: n_units // 2]] = True
    return calibration


def heldout_selection(unit_dir: Path, rng: np.random.Generator, references: np.ndarray) -> pd.DataFrame:
    records = []
    for test in TESTS:
        for path in sorted(unit_dir.glob(f"*__{test}__*.csv")):
            model, values, human = load_run(path)
            n_units, final = values.shape[0], values.shape[1] - 1
            gains, chosen = [], []
            for _ in range(N_SPLITS):
                calibration = calibration_half(test, n_units, references, rng)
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


def heldout_mean_ranks(unit_dir: Path, rng: np.random.Generator, references: np.ndarray) -> pd.DataFrame:
    """Mean ranks with the block chosen on one half and scored on the other (shared split)."""
    runs = {
        test: [load_run(path) for path in sorted(unit_dir.glob(f"*__{test}__*.csv"))]
        for test in TESTS
    }
    models = [model for model, _, _ in runs[TESTS[0]]]
    full_best = np.array(
        [[np.nanmax(layer_scores(test, v, h, np.arange(v.shape[0]))) for _, v, h in runs[test]]
         for test in TESTS]
    )
    full_ranks = np.apply_along_axis(lambda s: rankdata(-s), 1, full_best).mean(axis=0)
    ranks = np.empty((N_SPLITS, len(models)))
    for split in range(N_SPLITS):
        heldout = np.empty((len(TESTS), len(models)))
        for t_idx, test in enumerate(TESTS):
            n_units = runs[test][0][1].shape[0]
            calibration = calibration_half(test, n_units, references, rng)
            for m_idx, (_model, values, human) in enumerate(runs[test]):
                selected = int(np.nanargmax(layer_scores(test, values, human, np.where(calibration)[0])))
                heldout[t_idx, m_idx] = layer_scores(test, values, human, np.where(~calibration)[0])[selected]
        ranks[split] = np.apply_along_axis(lambda s: rankdata(-s), 1, heldout).mean(axis=0)
    leaders = ranks.argmin(axis=1)
    return pd.DataFrame(
        {
            "model_name": models,
            "full_data_mean_rank": full_ranks,
            "heldout_mean_rank_median": np.median(ranks, axis=0),
            "heldout_mean_rank_p2_5": np.percentile(ranks, 2.5, axis=0),
            "heldout_mean_rank_p97_5": np.percentile(ranks, 97.5, axis=0),
            "heldout_leader_fraction": [float(np.mean(leaders == m)) for m in range(len(models))],
            "n_splits": N_SPLITS,
        }
    )


def tid_reference_bootstrap(unit_dir: Path, rng: np.random.Generator, references: np.ndarray) -> pd.DataFrame:
    runs = {}
    for path in sorted(unit_dir.glob(f"*__{TID_EXPERIMENT}__*.csv")):
        model, values, human = load_run(path)
        runs[model] = (values, human.astype(float))
    members = [np.where(references == ref)[0] for ref in range(references.max() + 1)]
    samples = [
        np.concatenate([members[ref] for ref in rng.integers(0, len(members), len(members))])
        for _ in range(N_BOOTSTRAPS)
    ]
    # Rows: replicates; columns: blocks. The best block is re-selected in every replicate.
    layer_boot = {
        model: np.array([layer_scores(TID_EXPERIMENT, values, mos, idx) for idx in samples])
        for model, (values, mos) in runs.items()
    }
    full = {
        model: layer_scores(TID_EXPERIMENT, values, mos, np.arange(len(mos)))
        for model, (values, mos) in runs.items()
    }
    records = []
    for model in runs:
        record = {"model_name": model}
        for rule, pick, point in [
            ("final", lambda b: b[:, -1], lambda f: f[-1]),
            ("best", lambda b: np.nanmax(b, axis=1), np.nanmax),
        ]:
            scores, reference = pick(layer_boot[model]), pick(layer_boot[REFERENCE_MODEL])
            delta = scores - reference
            record |= {
                f"{rule}_score": float(point(full[model])),
                f"{rule}_ci_lower": float(np.percentile(scores, 2.5)),
                f"{rule}_ci_upper": float(np.percentile(scores, 97.5)),
                f"{rule}_delta_vs_reference": float(point(full[model]) - point(full[REFERENCE_MODEL])),
                f"{rule}_delta_ci_lower": float(np.percentile(delta, 2.5)),
                f"{rule}_delta_ci_upper": float(np.percentile(delta, 97.5)),
            }
        records.append(record | {"resampling_unit": "reference image (25)", "n_bootstraps": N_BOOTSTRAPS})
    return pd.DataFrame(records)


def mean_rank_bootstrap(unit_dir: Path, rng: np.random.Generator, references: np.ndarray) -> pd.DataFrame:
    runs = {
        test: [load_run(path) for path in sorted(unit_dir.glob(f"*__{test}__*.csv"))]
        for test in TESTS
    }
    models = [model for model, _, _ in runs[TESTS[0]]]
    best = np.empty((N_RANK_BOOTSTRAPS, len(TESTS), len(models)))
    final = np.empty_like(best)
    for b in range(N_RANK_BOOTSTRAPS):
        for t_idx, test in enumerate(TESTS):
            n_units = runs[test][0][1].shape[0]
            if test == TID_EXPERIMENT:
                drawn = rng.integers(0, references.max() + 1, references.max() + 1)
                idx = np.concatenate([np.where(references == ref)[0] for ref in drawn])
            else:
                idx = rng.integers(0, n_units, n_units)
            for m_idx, (_model, values, human) in enumerate(runs[test]):
                scores = layer_scores(test, values, human, idx)
                best[b, t_idx, m_idx] = np.nanmax(scores)
                final[b, t_idx, m_idx] = scores[-1]
    records = []
    for rule, scores in [("best", best), ("final", final)]:
        for subset, keep in [("all tests", np.ones(len(TESTS), bool)),
                             ("without LEVELS", np.array([t not in LEVELS_TESTS for t in TESTS]))]:
            ranks = np.apply_along_axis(lambda s: rankdata(-s), 2, scores[:, keep, :]).mean(axis=1)
            leaders = ranks.argmin(axis=1)
            for m_idx, model in enumerate(models):
                records.append(
                    {
                        "rule": rule,
                        "tests": subset,
                        "model_name": model,
                        "mean_rank_median": float(np.median(ranks[:, m_idx])),
                        "mean_rank_ci_lower": float(np.percentile(ranks[:, m_idx], 2.5)),
                        "mean_rank_ci_upper": float(np.percentile(ranks[:, m_idx], 97.5)),
                        "leader_fraction": float(np.mean(leaders == m_idx)),
                        "n_bootstraps": N_RANK_BOOTSTRAPS,
                    }
                )
    return pd.DataFrame(records)


def nights_test_split(unit_dir: Path, metadata_path: Path) -> pd.DataFrame:
    metadata = pd.read_csv(metadata_path)
    human = np.where(metadata.left_vote.to_numpy() == 1, "left", "right")
    records = []
    for path in sorted(unit_dir.glob("*__nights-preference-accuracy__*.csv")):
        frame = pd.read_csv(path)
        first = frame[frame.layer_index == frame.layer_index.min()].sort_values("unit_index")
        if not np.array_equal(first.human_value.to_numpy(dtype=str), human):
            raise ValueError(f"{path.name}: NIGHTS metadata order does not match the sidecar")
        correct = frame.pivot(index="unit_index", columns="layer_index", values="is_correct").sort_index()
        test = metadata.split.to_numpy() == "test"
        for subset, mask in [("all", np.ones(len(test), bool)), ("test", test)]:
            accuracy = correct.to_numpy(dtype=float)[mask].mean(axis=0)
            records.append(
                {
                    "model_name": str(frame.model_name.iloc[0]),
                    "subset": subset,
                    "n_triplets": int(mask.sum()),
                    "best_accuracy": float(accuracy.max()),
                    "best_layer": int(accuracy.argmax()),
                    "final_accuracy": float(accuracy[-1]),
                }
            )
    return pd.DataFrame(records)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    _, tid_values, tid_human = load_run(next(args.unit_dir.glob(f"*__{TID_EXPERIMENT}__*.csv")))
    references = tid_reference_groups(tid_values.shape[0], tid_human, args.tid_metadata)
    heldout = heldout_selection(args.unit_dir, rng, references)
    heldout.to_csv(args.output_dir / "framework_layer_selection_heldout.csv", index=False)
    tid = tid_reference_bootstrap(args.unit_dir, rng, references)
    tid.to_csv(args.output_dir / "framework_tid_reference_bootstrap.csv", index=False)
    ranks = mean_rank_bootstrap(args.unit_dir, rng, references)
    ranks.to_csv(args.output_dir / "framework_mean_rank_bootstrap.csv", index=False)
    print(ranks.round(3).to_string(index=False))
    if args.nights_metadata is not None:
        nights = nights_test_split(args.unit_dir, args.nights_metadata)
        nights.to_csv(args.output_dir / "framework_nights_test_split.csv", index=False)
        print(nights.round(3).to_string(index=False))
    heldout_ranks = heldout_mean_ranks(args.unit_dir, rng, references)
    heldout_ranks.to_csv(args.output_dir / "framework_heldout_mean_ranks.csv", index=False)
    print(heldout.round(3).to_string(index=False))
    print(heldout_ranks.round(3).to_string(index=False))
    print(tid.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
