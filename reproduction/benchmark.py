"""Single-thread CPU benchmark of the released Photon 1.0 runtime (photon_runtime), end to end.

Reports, per stream:
  - total wall time / lines -> throughput (lines/s) on one thread, including new-template encoding
  - steady-state per-window latency (windows that contain no new template): mean, p50, p95, p99
  - per-new-template latency (scoring encoder + reference encoder + hashing, batch of new templates per window)
Streams: the four HPC logs (first N raw lines, LogLLM header fields stripped) and RCAEval RE3 cases.
No investigator is attached (zero-shot), so the alert/refit path runs only for verdict-free alerts.

Run: python reproduction/benchmark.py --raw-dir data/raw --rcaeval-dir data/rcaeval
(either data source is optional; HPC raw files as in prepare_hpc.py, RCAEval as in verify_rcaeval.py)
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import sys  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from photon_runtime import PhotonDetector, PhotonModel  # noqa: E402

HPC = {
    "bgl": ("BGL/BGL.log", "plain", 9),
    "liberty": ("liberty2.gz", "gz", 8),
    "spirit": ("spirit2.gz", "gz", 8),
    "thunderbird": ("Thunderbird.tar.gz", "tgz", 8),
}


def hpc_lines(raw_dir: Path, name: str, n: int):
    rel, kind, _ = HPC[name]
    p = raw_dir / rel
    if kind == "plain":
        f, proc = open(p, "rb"), None
    else:
        cmd = ["gzip", "-dc", str(p)] if kind == "gz" else ["tar", "-xOzf", str(p)]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        f = proc.stdout
    try:
        for ln in itertools.islice(f, n):
            yield ln.decode("latin-1").rstrip("\n")
    finally:
        f.close()
        if proc is not None:
            proc.terminate()
            proc.wait()


def run_stream(model: PhotonModel, lines, header_fields: int) -> dict:
    det = PhotonDetector(model, header_fields=header_fields, record_window_latency=True)
    new_counts = []
    t0 = time.perf_counter()
    for r in det.run(lines, investigator=None, flush=False):
        new_counts.append(r.n_new_templates)
    wall = time.perf_counter() - t0
    s = det.stats
    ms = np.array(s.window_ms)
    nc = np.array(new_counts)
    steady = ms[nc == 0]
    out = {
        "lines": s.lines,
        "windows": s.windows,
        "templates": s.templates,
        "new_template_rate_per_line": s.templates / max(s.lines, 1),
        "wall_seconds": round(wall, 2),
        "lines_per_second": round(s.lines / wall, 1),
        "mean_ms_per_window_all": round(float(ms.mean()), 4),
        "share_of_time_in_new_templates": round(s.cold_seconds / max(s.total_seconds, 1e-9), 4),
        "ms_per_new_template": round(1000 * s.cold_seconds / max(s.templates, 1), 2),
        "alerts": s.alerts,
    }
    if len(steady):
        out.update({
            "steady_windows": int(len(steady)),
            "steady_mean_ms": round(float(steady.mean()), 4),
            "steady_p50_ms": round(float(np.percentile(steady, 50)), 4),
            "steady_p95_ms": round(float(np.percentile(steady, 95)), 4),
            "steady_p99_ms": round(float(np.percentile(steady, 99)), 4),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="superloglabs/photon-1.0")
    ap.add_argument("--raw-dir", type=Path, help="HPC raw files (BGL/BGL.log, liberty2.gz, ...)")
    ap.add_argument("--rcaeval-dir", type=Path, help="RCAEval RE3 cases (re3*/logs.parquet)")
    ap.add_argument("--hpc-lines", type=int, default=1_000_000)
    ap.add_argument("--rcaeval-cases", type=int, default=6)
    ap.add_argument("--out", type=Path, default=Path("benchmark_results.json"))
    a = ap.parse_args()

    import torch

    torch.set_num_threads(1)
    model = PhotonModel(a.model, num_threads=1)
    res = {"threads": torch.get_num_threads(), "hpc": {}, "rcaeval": {}}

    # Isolated single-template latency (batch of 1), the worst case for a new template.
    tpls = [f"kernel: process {i} failed to allocate <*> pages on node <*>" for i in range(64)]
    model.cold_outputs(tpls[:4], batch_size=1)
    t0 = time.perf_counter()
    for t in tpls:
        model.cold_outputs([t], batch_size=1)
    res["single_new_template_ms"] = round(1000 * (time.perf_counter() - t0) / len(tpls), 2)
    print("single new template (batch 1):", res["single_new_template_ms"], "ms", flush=True)

    for name, (_, _, hf) in (HPC.items() if a.raw_dir else []):
        r = run_stream(model, hpc_lines(a.raw_dir, name, a.hpc_lines), hf)
        res["hpc"][name] = r
        print(name, json.dumps(r), flush=True)

    import pandas as pd

    cases = sorted(a.rcaeval_dir.glob("re3*/logs.parquet")) if a.rcaeval_dir else []
    pick = [cases[i] for i in np.linspace(0, len(cases) - 1, a.rcaeval_cases).astype(int)] if cases else []
    for p in pick:
        df = pd.read_parquet(p, columns=["timestamp", "message"]).sort_values("timestamp", kind="mergesort")
        r = run_stream(model, (str(m) for m in df["message"].astype(str).tolist()), 0)
        res["rcaeval"][p.parent.name] = r
        print(p.parent.name, json.dumps(r), flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
