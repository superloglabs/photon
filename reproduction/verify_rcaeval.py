"""Reproduce the held-out RCAEval RE3 results (paper Table 5) with the released Photon 1.0 model, frozen.

Data: the 90 RE3 cases of the public RCAEval dataset (MIT), e.g.
  python -c "from huggingface_hub import snapshot_download; snapshot_download('phamquiluan/RCAEval', \
      repo_type='dataset', allow_patterns='re3*', local_dir='data/rcaeval')"

  python reproduction/verify_rcaeval.py --data-dir data/rcaeval [--masker eval|runtime]

--masker eval     the Python regex masker used for the paper run (default; tests the weights and adapter)
--masker runtime  the released C masker (tests the package end to end)

Fault-induced templates are defined per case: first seen after injection, or a >10x line-rate increase.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from photon_repro.evaluator import _prf  # noqa: E402
from photon_repro.masking import LOGLLM_PATTERNS  # noqa: E402
from photon_runtime import Masker, PhotonModel  # noqa: E402
from photon_runtime.adapter import OnlineAdapter  # noqa: E402

_DOTS_RE = re.compile(r"[\.]{3,}")
_COMBINED_RE = re.compile("|".join(LOGLLM_PATTERNS))
SUITES = {"RE3-OB": "re3ob", "RE3-SS": "re3ss", "RE3-TT": "re3tt"}
W = 100


def mask_eval(msg: str) -> str:
    """Masker used for the paper's RCAEval run: collapse whitespace, truncate, LogLLM regex, bare 0 -> <0>."""
    if not msg:
        return ""
    s = " ".join(str(msg).split())[:400]
    s = _DOTS_RE.sub(".. ", s)
    return _COMBINED_RE.sub(lambda m: "<0>" if m.group(0) == "0" else "<*>", s)


def load_cases(data_dir: Path, masker: str):
    rt = Masker(preserve_zero=True, max_chars=400) if masker == "runtime" else None
    g_id: dict[str, int] = {}
    g_tpls: list[str] = []
    cases = []
    for suite, pfx in SUITES.items():
        for cdir in sorted(p.parent for p in data_dir.glob(f"{pfx}_*/logs.parquet")):
            df = pd.read_parquet(cdir / "logs.parquet", columns=["timestamp", "message"])
            inj = int((cdir / "inject_time.txt").read_text().strip())
            if not df["timestamp"].is_monotonic_increasing:
                df = df.sort_values("timestamp", kind="mergesort")
            ts = df["timestamp"].to_numpy(dtype=np.int64)
            msgs = df["message"].astype(str).tolist()
            uniq = list(dict.fromkeys(msgs))
            if rt is None:
                masked = [mask_eval(m) for m in uniq]
            else:
                masked = []
                for i in range(0, len(uniq), 4096):
                    masked.extend(rt.mask([str(x) for x in uniq[i : i + 4096]]))
            raw_map = {}
            for m, mt in zip(uniq, masked):
                if mt not in g_id:
                    g_id[mt] = len(g_tpls)
                    g_tpls.append(mt)
                raw_map[m] = g_id[mt]
            tids = np.fromiter((raw_map[m] for m in msgs), dtype=np.int32, count=len(msgs))
            cases.append({"suite": suite, "case": cdir.name, "ts": ts, "tids": tids, "inject": inj})
    return cases, g_tpls


def run_case(c, co, cfg, anchors):
    ts, g_tids, inj = c["ts"], c["tids"], c["inject"]
    n_win = len(g_tids) // W
    if n_win < 4:
        return None
    ts_w = ts[: n_win * W].reshape(n_win, W)
    uniq_g, inv = np.unique(g_tids[: n_win * W], return_inverse=True)
    loc_w = inv.reshape(n_win, W)
    M = len(uniq_g)
    pre_l = ts[: n_win * W] < inj
    pre_dur = max(float(inj - ts[0]), 1.0)
    post_dur = max(float(ts[n_win * W - 1] - inj), 1.0)
    pre_cnt = np.bincount(loc_w.ravel()[pre_l], minlength=M)
    post_cnt = np.bincount(loc_w.ravel()[~pre_l], minlength=M)
    oracle = (((pre_cnt == 0) & (post_cnt > 0)) |
              ((post_cnt >= 2) & (post_cnt / post_dur > 10.0 * np.maximum(pre_cnt / pre_dur, 1e-6)))).astype(np.uint8)
    pre_win, post_win = ts_w[:, -1] < inj, ts_w[:, -1] >= inj
    has_fault = np.any(oracle[loc_w] == 1, axis=1) & post_win

    ad = OnlineAdapter(cfg, anchors)
    ad.add_templates(co.dense[uniq_g], co.hybrid[uniq_g], co.z_sev34[uniq_g], co.z_yesno[uniq_g], co.z_src[uniq_g])
    preds = np.zeros(n_win, dtype=np.uint8)
    judged: dict[int, int] = {}
    first = None
    for w in range(n_win):
        u, cnt = np.unique(loc_w[w], return_counts=True)
        counts = {int(x): int(y) for x, y in zip(u, cnt)}
        d = ad.predict(counts)
        if d.is_anomalous:
            preds[w] = 1
            if post_win[w] and first is None:
                first = int(ts_w[w, -1])
            new = {}
            for s in d.suspect_tids:
                if s not in judged:
                    judged[s] = new[s] = int(oracle[s])
            ad.update_from_verdicts(list(counts), new)
        else:
            ad.observe_normal()
    prf = _prf(has_fault.astype(np.uint8), preds)
    return {
        "suite": c["suite"], "case": c["case"], "log_visible": bool(has_fault.any()),
        "detected": first is not None, "ttd_sec": float(first - inj) if first is not None else None,
        "pre_win_fpr": float(preds[pre_win].mean()) if pre_win.any() else 0.0,
        "f1": prf["f1"], "recall": prf["recall"], "win_fdr": prf["fdr"],
        "calls": len(judged), "fp_calls": sum(v == 0 for v in judged.values()),
        "n_templates": int(M), "n_benign": int(M - oracle.sum()),
    }


def summarize(rows):
    vis = [r for r in rows if r["log_visible"]]
    ttd = [r["ttd_sec"] for r in vis if r["ttd_sec"] is not None]
    calls, fp = sum(r["calls"] for r in vis), sum(r["fp_calls"] for r in vis)
    return {
        "case_detection_rate": float(np.mean([r["detected"] for r in vis])),
        "median_ttd_sec": float(np.median(ttd)) if ttd else -1.0,
        "mean_f1": float(np.mean([r["f1"] for r in vis])),
        "mean_recall": float(np.mean([r["recall"] for r in vis])),
        "mean_win_fdr": float(np.mean([r["win_fdr"] for r in vis])),
        "mean_pre_win_fpr": float(np.mean([r["pre_win_fpr"] for r in rows])),
        "mean_calls_per_case": float(np.mean([r["calls"] for r in vis])),
        "pooled_pat_fp_rate": fp / max(calls, 1),
        "pooled_ben_fpr": fp / max(sum(r["n_benign"] for r in vis), 1),
        "call_reduction_vs_query_all": sum(r["n_templates"] for r in vis) / max(calls, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--model", default="superloglabs/photon-1.0")
    ap.add_argument("--masker", choices=["eval", "runtime"], default="eval")
    ap.add_argument("--threads", type=int, default=None, help="torch threads for encoding (default: all)")
    ap.add_argument("--out", type=Path, default=Path("rcaeval_results.json"))
    a = ap.parse_args()

    t0 = time.perf_counter()
    model = PhotonModel(a.model, num_threads=a.threads)
    cases, tpls = load_cases(a.data_dir, a.masker)
    if len(cases) != 90:
        raise SystemExit(f"expected 90 RE3 cases under {a.data_dir}, found {len(cases)}")
    print(f"{len(cases)} cases, {len(tpls):,} templates; encoding (this is the slow part)...", flush=True)
    co = model.cold_outputs(tpls, batch_size=256)
    rows = [r for c in cases if (r := run_case(c, co, model.adapter_config, model.anchor_hybrid)) is not None]

    exp = json.loads((HERE / "expected" / "rcaeval_re3.json").read_text())
    got = {"overall": summarize(rows), "suites": {s: summarize([r for r in rows if r["suite"] == s]) for s in SUITES}}
    ok = True
    print(f"\n{'':8s} {'metric':28s} {'paper':>10s} {'this run':>10s}")
    for grp in list(SUITES) + ["overall"]:
        g = got["overall"] if grp == "overall" else got["suites"][grp]
        e = exp["overall"] if grp == "overall" else exp["suites"][grp]
        for k, v in g.items():
            tol = 0.01 * abs(e[k]) if k == "call_reduction_vs_query_all" else 5e-4
            flag = "" if abs(v - e[k]) <= tol else "  MISMATCH"
            ok &= not flag
            print(f"{grp:8s} {k:28s} {e[k]:10.4f} {v:10.4f}{flag}")
    detected = sorted(r["case"] for r in rows if r["detected"])
    flips = sorted(set(detected) ^ set(exp["detected_cases"]))
    ok &= not flips
    print(f"\ncases detected: {len(detected)}/90; differ from paper run: {flips or 'none'}")
    print(f"total {time.perf_counter() - t0:.0f}s")
    a.out.write_text(json.dumps({**got, "masker": a.masker, "detection_flips": flips, "all_match": ok, "cases": rows}, indent=2))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
