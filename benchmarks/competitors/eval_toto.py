"""Stage 2 of the Datadog Toto baseline: replay the stream on Toto forecasts.

Reads results/toto/<model>/<system>.npz from forecast_toto.py or forecast_ewma.py. A template in a
window is a spike when its count is above Toto's forecast:

    z = (count - q90) / max(q90 - q10, 1)

Two modes, matching eval_llm.py:
  - toto_alone: a window alerts when any template has z >= tau. Investigator
    calls = distinct templates that ever fired.
  - toto_cache: 1-strike verdict cache. Confirmed faults always alert,
    confirmed benign templates are muted, and each window spends at most one
    new call, on its highest-z unjudged spike.

Run:
    python benchmarks/competitors/eval_toto.py --cache-dir data/cache --model 22m
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from common import RESULTS, SYSTEMS, _prf, compute_oracle_table, load_all
TAUS = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0, 34.0, 55.0, 100.0]


def spike_scores(npz) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q = npz["q"]
    z = (npz["count"] - q[:, 8]) / np.maximum(q[:, 8] - q[:, 0], 1.0)
    return npz["window"], npz["tid"], z.astype(np.float64)


def replay(w, t, z, n_win, win_labels, oracle, tau: float, use_cache: bool) -> dict:
    preds = np.zeros(n_win, dtype=np.uint8)
    if not use_cache:
        fire = z >= tau
        preds[np.unique(w[fire])] = 1
        fired_tids = np.unique(t[fire])
        calls = int(fired_tids.size)
        fp_calls = int((oracle[fired_tids] == 0).sum())
    else:
        row_start = np.searchsorted(w, np.arange(n_win + 1))
        judged: dict[int, int] = {}
        for i in range(n_win):
            r0, r1 = row_start[i], row_start[i + 1]
            fired = False
            best_z, best_t = -np.inf, -1
            for r in range(r0, r1):
                ti = int(t[r])
                v = judged.get(ti)
                if v == 1:
                    fired = True
                    break
                if v is None and z[r] >= tau and z[r] > best_z:
                    best_z, best_t = z[r], ti
            if not fired and best_t >= 0:
                fired = True
                judged[best_t] = int(oracle[best_t])
            preds[i] = 1 if fired else 0
        calls = len(judged)
        fp_calls = sum(1 for v in judged.values() if v == 0)

    prf = _prf(win_labels, preds)
    n_ben = int((oracle == 0).sum())
    return {
        "f1": prf["f1"],
        "precision": prf["precision"],
        "recall": prf["recall"],
        "win_fdr": prf["fdr"],
        "alerts": int(preds.sum()),
        "calls": calls,
        "fp_calls": fp_calls,
        "tp_calls": calls - fp_calls,
        "pat_fp_rate": fp_calls / max(calls, 1),
        "ben_fpr": fp_calls / max(n_ben, 1),
    }


def summarize(by_s: dict) -> dict:
    return {
        "mean_f1": float(np.mean([by_s[s]["f1"] for s in SYSTEMS])),
        "mean_recall": float(np.mean([by_s[s]["recall"] for s in SYSTEMS])),
        "mean_win_fdr": float(np.mean([by_s[s]["win_fdr"] for s in SYSTEMS])),
        "total_calls": int(sum(by_s[s]["calls"] for s in SYSTEMS)),
        "total_fp_calls": int(sum(by_s[s]["fp_calls"] for s in SYSTEMS)),
        "per_system_f1": {s: round(by_s[s]["f1"], 4) for s in SYSTEMS},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True, help="template cache from reproduction/prepare_hpc.py")
    ap.add_argument("--out-dir", type=Path, default=RESULTS / "toto")
    ap.add_argument("--model", default="22m")
    args = ap.parse_args()
    run_dir = args.out_dir / args.model
    meta = json.loads((run_dir / "meta.json").read_text())

    data = {}
    datasets = load_all(args.cache_dir)
    for s in SYSTEMS:
        ds = datasets[s]
        _, win_labels = ds.window_arrays(window_size=100, step_size=100)
        oracle = compute_oracle_table(ds)[0]
        w, t, z = spike_scores(np.load(run_dir / f"{s}.npz"))
        n_win = len(win_labels)
        # Window score for AP: max spike score in the window.
        win_score = np.full(n_win, -1e9)
        np.maximum.at(win_score, w, z)
        ap_s = float(average_precision_score(win_labels, win_score))
        data[s] = (w, t, z, n_win, win_labels, oracle, ap_s)
        print(f"{s}: {n_win} windows, window AP of max spike score = {ap_s:.4f}", flush=True)

    sweep = {}
    for mode, use_cache in [("toto_alone", False), ("toto_cache", True)]:
        for tau in TAUS:
            by_s = {s: replay(*data[s][:6], tau=tau, use_cache=use_cache) for s in SYSTEMS}
            key = f"{mode}_tau{tau:g}"
            sweep[key] = {"mode": mode, "tau": tau, "per_target": by_s, "summary": summarize(by_s)}
            sm = sweep[key]["summary"]
            print(
                f"  {key:22s} F1={sm['mean_f1']:.4f} R={sm['mean_recall']:.4f} "
                f"winFDR={sm['mean_win_fdr']:.2%} calls={sm['total_calls']} {sm['per_system_f1']}",
                flush=True,
            )

    # Best threshold by mean F1 (how the Opus rows were picked), and an honest
    # leave-one-system-out pick: tau chosen on the other 3 systems only.
    best, loo = {}, {}
    for mode in ["toto_alone", "toto_cache"]:
        keys = [k for k in sweep if sweep[k]["mode"] == mode]
        kb = max(keys, key=lambda k: sweep[k]["summary"]["mean_f1"])
        best[mode] = {"tau": sweep[kb]["tau"], **sweep[kb]["summary"]}
        per = {}
        for s in SYSTEMS:
            others = [o for o in SYSTEMS if o != s]
            k = max(keys, key=lambda k: np.mean([sweep[k]["per_target"][o]["f1"] for o in others]))
            per[s] = {"tau": sweep[k]["tau"], **sweep[k]["per_target"][s]}
        loo[mode] = {"per_target": per, "summary": summarize(per)}
        print(f"BEST {mode}: {best[mode]}")
        print(f"LOO  {mode}: {loo[mode]['summary']} taus={ {s: per[s]['tau'] for s in SYSTEMS} }")

    out = {
        "model": meta["model"],
        "forecast": {k: meta[k] for k in ["context", "horizon"]},
        "timing": meta["timing"],
        "window_ap": {s: data[s][6] for s in SYSTEMS},
        "best_by_mean_f1": best,
        "loo_selected": loo,
        "sweep": sweep,
    }
    (run_dir / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {run_dir / 'results.json'}")


if __name__ == "__main__":
    main()
