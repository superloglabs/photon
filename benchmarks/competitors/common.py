"""Shared protocol for the competitor baselines.

Every baseline is replayed on the same stream as Photon's leave-one-out check
(`reproduction/verify_loo.py`): BGL, Liberty, Spirit and Thunderbird, 29.7M
lines, 100-line windows, the zero-track template cache built by
`reproduction/prepare_hpc.py`, and the same exact oracle as investigator.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "reproduction"))

from photon_repro.data import DATASET_SPECS, SystemDataset, load_dataset  # noqa: E402
from photon_repro.evaluator import _prf, compute_oracle_table  # noqa: E402

SYSTEMS = list(DATASET_SPECS.keys())  # bgl, liberty, spirit, thunderbird
RESULTS = HERE / "results"

__all__ = [
    "RESULTS",
    "SYSTEMS",
    "_prf",
    "compute_oracle_table",
    "load_all",
    "global_templates",
    "replay_scores",
    "summarize",
]


def load_all(cache_dir: Path) -> dict[str, SystemDataset]:
    return {s: load_dataset(s, cache_dir=cache_dir, auto_build=False) for s in SYSTEMS}


def global_templates(datasets: dict[str, SystemDataset]) -> tuple[list[str], dict[str, list[int]]]:
    """Deduplicate template text across the four systems (6,011 per-system -> 4,843 unique).

    Returns the unique texts and, per system, the global id of each local template.
    System names are never sent to a model.
    """
    unique: list[str] = []
    index: dict[str, int] = {}
    per_system: dict[str, list[int]] = {}
    for s in SYSTEMS:
        gids = []
        for t in datasets[s].templates:
            key = t if t else "(empty)"
            gid = index.get(key)
            if gid is None:
                gid = len(unique)
                index[key] = gid
                unique.append(key)
            gids.append(gid)
        per_system[s] = gids
    return unique, per_system


def replay_scores(ds: SystemDataset, scores: np.ndarray, threshold: float, use_cache: bool) -> dict:
    """Replay the stream with one score per template.

    use_cache=False (zero-shot): a window alerts when any of its templates scores
    >= threshold. Investigator calls = distinct templates that ever fired.

    use_cache=True (1-strike verdict cache, the loop Photon runs in): a template
    the investigator confirmed as a fault always alerts, a confirmed benign
    template is muted, and each window spends at most one new call, on its
    highest-scoring unjudged template at or above the threshold.
    """
    win_tids, win_labels = ds.window_arrays(window_size=100, step_size=100)
    oracle, _, _ = compute_oracle_table(ds)
    n_win = len(win_labels)
    preds = np.zeros(n_win, dtype=np.uint8)

    if not use_cache:
        flagged = scores >= threshold
        preds = np.any(flagged[win_tids], axis=1).astype(np.uint8)
        fired = np.unique(win_tids[preds == 1])
        fired = fired[flagged[fired]]
        calls = int(len(fired))
        fp_calls = int((oracle[fired] == 0).sum())
    else:
        judged: dict[int, int] = {}
        for w in range(n_win):
            uniq = np.unique(win_tids[w])
            fired_w = any(judged.get(int(u)) == 1 for u in uniq)
            if not fired_w:
                best_sc, best_u = -1.0, -1
                for u in uniq:
                    ui = int(u)
                    if judged.get(ui) == 0:
                        continue
                    sc = float(scores[ui])
                    if sc >= threshold and sc > best_sc:
                        best_sc, best_u = sc, ui
                if best_u >= 0:
                    fired_w = True
                    judged[best_u] = int(oracle[best_u])
            preds[w] = 1 if fired_w else 0
        calls = len(judged)
        fp_calls = sum(1 for v in judged.values() if v == 0)

    prf = _prf(win_labels, preds)
    n_ben = int((oracle == 0).sum())
    return {
        "f1": prf["f1"],
        "precision": prf["precision"],
        "recall": prf["recall"],
        "win_fdr": prf["fdr"],
        "calls": calls,
        "fp_calls": fp_calls,
        "tp_calls": calls - fp_calls,
        "pat_fp_rate": fp_calls / max(calls, 1),
        "ben_fpr": fp_calls / max(n_ben, 1),
    }


def summarize(by_s: dict) -> dict:
    tot_calls = int(sum(by_s[s]["calls"] for s in SYSTEMS))
    tot_fp = int(sum(by_s[s]["fp_calls"] for s in SYSTEMS))
    return {
        "mean_f1": float(np.mean([by_s[s]["f1"] for s in SYSTEMS])),
        "mean_recall": float(np.mean([by_s[s]["recall"] for s in SYSTEMS])),
        "mean_win_fdr": float(np.mean([by_s[s]["win_fdr"] for s in SYSTEMS])),
        "total_calls": tot_calls,
        "total_fp_calls": tot_fp,
        "pooled_pat_fp": tot_fp / max(tot_calls, 1),
        "mean_ben_fpr": float(np.mean([by_s[s]["ben_fpr"] for s in SYSTEMS])),
    }
