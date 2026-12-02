"""Reproduce the paper's main result (nested leave-one-system-out, Table 2) from the released fold checkpoints.

For each target system T, the fold checkpoint trained on the other three systems scores T's templates,
the v4 online adapter runs over T's full log stream with an exact oracle, and the result is compared
with reproduction/expected/loo.json.

  python reproduction/prepare_hpc.py --raw-dir data/raw --cache-dir data/cache
  python reproduction/verify_loo.py --cache-dir data/cache [--model superloglabs/photon-1.0]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from photon_repro.champion import ChampionV4Config, PhotonChampionV4  # noqa: E402
from photon_repro.data import DATASET_SPECS, load_dataset  # noqa: E402
from photon_repro.evaluator import compute_oracle_table, evaluate_online_stream  # noqa: E402
from photon_runtime.model import PhotonModel, resolve_model_dir  # noqa: E402

LEVELS = ("INFO", "WARNING", "ERROR", "SEVERE", "FATAL", "FAILURE", "NONE")


def production_hybrid(templates: list[str], levels: list[str], dense: np.ndarray) -> np.ndarray:
    """Dense + hashed word/char/prefix n-grams + structured log-level one-hot (BGL only)."""
    clean = [t if t else "(empty)" for t in templates]
    prefixes = [" ".join(t.split()[:3]) for t in clean]
    hv_w = HashingVectorizer(n_features=1024, ngram_range=(1, 2), norm="l2", alternate_sign=False)
    hv_c = HashingVectorizer(n_features=1024, analyzer="char_wb", ngram_range=(3, 5), norm="l2", alternate_sign=False)
    hv_p = HashingVectorizer(n_features=512, ngram_range=(1, 2), norm="l2", alternate_sign=False)
    Xl = np.zeros((len(templates), len(LEVELS)), dtype=np.float32)
    for i, lvl in enumerate(levels):
        if lvl != "NONE" and lvl in LEVELS:
            Xl[i, LEVELS.index(lvl)] = 1.0
    H = np.hstack([
        0.65 * dense,
        0.45 * hv_w.transform(clean).toarray().astype(np.float32),
        0.35 * hv_c.transform(clean).toarray().astype(np.float32),
        0.55 * hv_p.transform(prefixes).toarray().astype(np.float32),
        0.85 * Xl,
    ]).astype(np.float32)
    return H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--model", default="superloglabs/photon-1.0")
    ap.add_argument("--threads", type=int, default=None, help="torch threads for encoding (default: all)")
    ap.add_argument("--out", type=Path, default=Path("loo_results.json"))
    a = ap.parse_args()

    model_dir = resolve_model_dir(a.model, include_reproduction=True)
    folds = json.loads((model_dir / "photon_config.json").read_text())["reproduction_loo_folds"]["folds"]
    expected = json.loads((HERE / "expected" / "loo.json").read_text())
    systems = list(DATASET_SPECS)
    data = {s: load_dataset(s, cache_dir=a.cache_dir, auto_build=False) for s in systems}
    oracles = {s: compute_oracle_table(data[s])[0] for s in systems}
    levels = {s: json.loads((a.cache_dir / s / "template_levels.json").read_text()) for s in systems}

    # Reference (stock bge-small) embeddings do not depend on the fold: compute once per system.
    base = PhotonModel(model_dir, num_threads=a.threads)
    dense = {s: base.raw_scores(data[s].templates, batch_size=256)[3] for s in systems}
    hyb = {s: production_hybrid(data[s].templates, levels[s], dense[s]) for s in systems}

    results, ok = {}, True
    for t in systems:
        f = folds[t]
        m = PhotonModel(model_dir, num_threads=a.threads, upper_override=model_dir / f["file"],
                        standardization=f["score_standardization"])
        s34, yn, src, _ = m.raw_scores(data[t].templates, batch_size=256)
        co = m.cold_outputs_from_raw(data[t].templates, s34, yn, src, dense[t])
        anchors = np.vstack([hyb[s][oracles[s] == 1] for s in systems if s != t]).astype(np.float32)
        det = PhotonChampionV4(ChampionV4Config(**f["adapter"]), source_fault_anchors_hyb=anchors)
        det.load_target_cold_outputs(dense[t], hyb[t], co.z_sev34, co.z_yesno, co.z_src)
        r = evaluate_online_stream(data[t], det, compute_ci=False)
        got = {"f1": r["full"]["f1"], "recall": r["full"]["recall"], "win_fdr": r["full"]["fdr"],
               "calls": r["verdicts"]["distinct_messages_judged"], "benign_calls": r["verdicts"]["judged_benign"]}
        exp = expected[t]
        match = all(abs(got[k] - exp[k]) < 5e-4 for k in ("f1", "recall", "win_fdr")) and \
            got["calls"] == exp["calls"] and got["benign_calls"] == exp["benign_calls"]
        ok &= match
        results[t] = {"got": got, "expected": exp, "match": match}
        print(f"{t:12s} F1 {got['f1']:.4f} (paper {exp['f1']:.4f})  recall {got['recall']:.4f}  "
              f"FDR {100 * got['win_fdr']:.2f}%  calls {got['calls']} ({got['benign_calls']} benign)  "
              f"{'OK' if match else 'MISMATCH'}", flush=True)
    mean = {k: float(np.mean([results[t]["got"][k] for t in systems])) for k in ("f1", "recall", "win_fdr")}
    total = sum(results[t]["got"]["calls"] for t in systems)
    print(f"{'mean':12s} F1 {mean['f1']:.4f}  recall {mean['recall']:.4f}  FDR {100 * mean['win_fdr']:.2f}%  "
          f"calls {total} total")
    a.out.write_text(json.dumps({"systems": results, "mean": mean, "total_calls": total, "all_match": ok}, indent=2))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
