"""Causal online stream evaluator and static 50/50 window-label evaluator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from sklearn.metrics import average_precision_score

from photon_repro.data import SystemDataset


@dataclass
class WindowPrediction:
    is_anomalous: bool
    score: float
    suspect_tids: list[int] = field(default_factory=list)


class OnlineStreamModel(Protocol):
    """Protocol for any causal streaming detector evaluated on target T."""

    def reset_for_target(self, templates: list[str]) -> None:
        """Reset per-target state before seeing line 1 of target T.

        NOTE: `templates` is passed ONLY as a lazy string-lookup table for
        template IDs actually encountered in the causal stream (simulating
        receiving the masked text of a never-seen template on the cold path).
        Models MUST NOT inspect `templates[tid]` before `tid` appears in a window.
        """
        ...

    def predict_window(self, window_tids: np.ndarray, window_idx: int) -> WindowPrediction:
        """Predict before seeing any oracle feedback for window_idx."""
        ...

    def update_from_verdicts(
        self,
        window_tids: np.ndarray,
        new_verdicts: dict[int, int],
        window_idx: int,
    ) -> None:
        """Called ONLY when predict_window returned is_anomalous=True."""
        ...

    def observe_normal(self, window_tids: np.ndarray, window_idx: int) -> None:
        """Called when predict_window returned is_anomalous=False (no verdicts)."""
        ...


def compute_oracle_table(dataset: SystemDataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-template oracle verdicts (1=fault iff >50% of lines anomalous, else 0).

    Returns (oracle_label [M], total_counts [M], anom_counts [M]).
    """
    m = dataset.n_templates
    total = np.bincount(dataset.template_ids, minlength=m)
    anom = np.bincount(dataset.template_ids, weights=dataset.line_labels, minlength=m).astype(np.int64)
    oracle = (anom * 2 > total).astype(np.uint8)
    return oracle, total, anom


def _prf(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    fdr = fp / (tp + fp) if (tp + fp) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "fdr": fdr,
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    """95% bootstrap confidence intervals over windows for precision, recall, F1."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    # Vectorized multinomial / resampling via counts of (tp, fp, fn, tn)
    tp_mask = (y_true == 1) & (y_pred == 1)
    fp_mask = (y_true == 0) & (y_pred == 1)
    fn_mask = (y_true == 1) & (y_pred == 0)
    tn_mask = (y_true == 0) & (y_pred == 0)
    probs = np.array([tp_mask.mean(), fp_mask.mean(), fn_mask.mean(), tn_mask.mean()])
    draws = rng.multinomial(n, probs, size=n_boot)
    tp, fp, fn = draws[:, 0], draws[:, 1], draws[:, 2]
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 1.0)
    rec = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 1.0)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    return {
        "precision_ci95": (float(np.percentile(prec, 2.5)), float(np.percentile(prec, 97.5))),
        "recall_ci95": (float(np.percentile(rec, 2.5)), float(np.percentile(rec, 97.5))),
        "f1_ci95": (float(np.percentile(f1, 2.5)), float(np.percentile(f1, 97.5))),
    }


def evaluate_online_stream(
    dataset: SystemDataset,
    model: OnlineStreamModel,
    window_size: int = 100,
    n_slices: int = 10,
    freeze_after_fraction: float | None = None,
    compute_ci: bool = True,
) -> dict:
    """Run the primary phaseless causal stream evaluation on target system T.

    Args:
        freeze_after_fraction: Optional diagnostic (e.g. 0.5) to freeze learning
            after that fraction of windows while continuing evaluation.
    """
    win_tids, win_labels = dataset.window_arrays(window_size=window_size, step_size=window_size)
    n_win = len(win_labels)
    line_lbls_w = dataset.line_labels[: n_win * window_size].reshape(n_win, window_size)

    oracle_label, _, _ = compute_oracle_table(dataset)

    model.reset_for_target(dataset.templates)

    preds = np.zeros(n_win, dtype=np.uint8)
    scores = np.zeros(n_win, dtype=np.float64)
    unjudged_anom_mask = np.zeros(n_win, dtype=bool)

    judged: dict[int, int] = {}
    first_seen_fault_flagged: dict[int, bool] = {}
    fault_tid_window_counts: dict[int, int] = {}

    freeze_idx = int(n_win * freeze_after_fraction) if freeze_after_fraction is not None else n_win

    for w in range(n_win):
        tids = win_tids[w]
        y_true = int(win_labels[w])

        # 1. Predict BEFORE any feedback
        pred = model.predict_window(tids, w)
        preds[w] = 1 if pred.is_anomalous else 0
        scores[w] = float(pred.score)

        # Track generalization metrics (unjudged anomalous windows & first occurrence of each faulty template)
        if y_true == 1:
            # Templates that actually produced anomalous lines in this window
            anom_pos = line_lbls_w[w] == 1
            faulty_tids_in_w = set(int(t) for t in tids[anom_pos])
            # Unjudged window: none of the faulty templates in this window have been judged yet
            if all(ft not in judged for ft in faulty_tids_in_w):
                unjudged_anom_mask[w] = True
            for ft in faulty_tids_in_w:
                fault_tid_window_counts[ft] = fault_tid_window_counts.get(ft, 0) + 1
                if ft not in first_seen_fault_flagged:
                    first_seen_fault_flagged[ft] = bool(pred.is_anomalous)

        # 2. Oracle feedback ONLY if flagged anomalous and before freeze point
        if pred.is_anomalous:
            if w < freeze_idx:
                # Only unjudged named suspects cost new verdicts (deduplicated)
                new_verdicts: dict[int, int] = {}
                # Validate suspects belong to window to prevent cheating
                w_set = set(int(t) for t in tids)
                for st in pred.suspect_tids:
                    st_int = int(st)
                    if st_int in w_set and st_int not in judged:
                        v = int(oracle_label[st_int])
                        judged[st_int] = v
                        new_verdicts[st_int] = v
                model.update_from_verdicts(tids, new_verdicts, w)
        else:
            if w < freeze_idx:
                model.observe_normal(tids, w)

    # Compute metrics: full stream + second half (last 50%)
    half = n_win // 2
    full_m = _prf(win_labels, preds)
    half_m = _prf(win_labels[half:], preds[half:])

    full_ap = float(average_precision_score(win_labels, scores)) if win_labels.sum() > 0 else 1.0
    half_ap = (
        float(average_precision_score(win_labels[half:], scores[half:]))
        if win_labels[half:].sum() > 0
        else 1.0
    )

    # Unjudged-window recall (full & second half)
    n_unj_full = int(unjudged_anom_mask.sum())
    unj_rec_full = (
        float(preds[unjudged_anom_mask].mean()) if n_unj_full > 0 else 1.0
    )
    unj_half_mask = unjudged_anom_mask[half:]
    n_unj_half = int(unj_half_mask.sum())
    unj_rec_half = (
        float(preds[half:][unj_half_mask].mean()) if n_unj_half > 0 else 1.0
    )

    # First-occurrence recall (distinct faulty templates: unweighted & window-weighted)
    n_faulty_tids = len(first_seen_fault_flagged)
    first_occ_rec = (
        float(sum(first_seen_fault_flagged.values()) / n_faulty_tids)
        if n_faulty_tids > 0
        else 1.0
    )
    total_ft_wins = sum(fault_tid_window_counts.values())
    first_occ_weighted_rec = (
        float(
            sum(
                fault_tid_window_counts[ft]
                for ft, ok in first_seen_fault_flagged.items()
                if ok
            )
            / total_ft_wins
        )
        if total_ft_wins > 0
        else 1.0
    )

    # Per-slice (decile) FDR and recall stability
    slice_edges = np.linspace(0, n_win, n_slices + 1, dtype=int)
    slice_fdrs: list[float] = []
    slice_recalls: list[float | None] = []
    slice_alerts: list[int] = []
    for i in range(n_slices):
        s, e = int(slice_edges[i]), int(slice_edges[i + 1])
        sm = _prf(win_labels[s:e], preds[s:e])
        n_al = sm["tp"] + sm["fp"]
        slice_alerts.append(n_al)
        slice_fdrs.append(sm["fdr"] if n_al > 0 else 0.0)
        slice_recalls.append(sm["recall"] if (sm["tp"] + sm["fn"]) > 0 else None)

    # Alert-block FDR (blocks of 100 alerts) so quiet deciles with 0-1 anomalies don't distort spam detection
    alert_indices = np.where(preds == 1)[0]
    block_fdrs: list[float] = []
    block_size = 100
    for b_start in range(0, len(alert_indices), block_size):
        b_idx = alert_indices[b_start : b_start + block_size]
        if len(b_idx) >= 20 or len(alert_indices) < 20:
            block_fdrs.append(float((win_labels[b_idx] == 0).mean()))

    # Non-trivial slice FDR (deciles with >= 20 alerts)
    nontrivial_slice_fdrs = [
        fdr for fdr, cnt in zip(slice_fdrs, slice_alerts) if cnt >= 20
    ]

    # Distinct-pattern (oracle-call) precision / FP rate
    n_judged = len(judged)
    n_judged_fault = int(sum(judged.values()))
    n_judged_benign = n_judged - n_judged_fault
    oracle_call_precision = (n_judged_fault / n_judged) if n_judged > 0 else 1.0
    oracle_call_fp_rate = (n_judged_benign / n_judged) if n_judged > 0 else 0.0

    result = {
        "system": dataset.name,
        "n_windows": n_win,
        "n_anomalous_windows": int(win_labels.sum()),
        "full": {
            **full_m,
            "ap": full_ap,
            "unjudged_window_recall": unj_rec_full,
            "n_unjudged_anomalous_windows": n_unj_full,
            "first_occurrence_recall": first_occ_rec,
            "first_occurrence_weighted_recall": first_occ_weighted_rec,
            "n_distinct_faulty_templates": n_faulty_tids,
        },
        "last50": {
            **half_m,
            "ap": half_ap,
            "unjudged_window_recall": unj_rec_half,
            "n_unjudged_anomalous_windows": n_unj_half,
        },
        "verdicts": {
            "distinct_messages_judged": n_judged,
            "judged_fault": n_judged_fault,
            "judged_benign": n_judged_benign,
            "oracle_call_precision": oracle_call_precision,
            "oracle_call_fp_rate": oracle_call_fp_rate,
            "total_alerts": int(preds.sum()),
            "fp_alerts": int(full_m["fp"]),
            "max_slice_fdr": float(max(slice_fdrs)) if slice_fdrs else 0.0,
            "max_nontrivial_slice_fdr": float(max(nontrivial_slice_fdrs)) if nontrivial_slice_fdrs else 0.0,
            "max_alert_block_fdr": float(max(block_fdrs)) if block_fdrs else 0.0,
            "slice_fdrs": [round(x, 4) for x in slice_fdrs],
            "slice_alerts": slice_alerts,
            "slice_recalls": [round(x, 4) if x is not None else None for x in slice_recalls],
        },
    }
    if compute_ci:
        result["full"]["ci95"] = bootstrap_ci(win_labels, preds)
        result["last50"]["ci95"] = bootstrap_ci(win_labels[half:], preds[half:])
    return result
