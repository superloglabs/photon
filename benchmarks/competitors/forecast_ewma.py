"""Control for the Toto baseline: per-template EWMA volume forecast.

Same output format as forecast_toto.py, so eval_toto_baseline.py scores it
unchanged. The forecast for window w uses only windows before w:
q50 = EWMA mean, q90/q10 = mean +/- 1.2816 * EWMA std (normal quantiles).

    python benchmarks/competitors/forecast_ewma.py --cache-dir data/cache --alpha 0.05
    python benchmarks/competitors/eval_toto.py --cache-dir data/cache --model ewma
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results" / "toto"
SYSTEMS = ["bgl", "liberty", "spirit", "thunderbird"]
WINDOW = 100
Z90 = 1.2816


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True, help="template cache from reproduction/prepare_hpc.py")
    ap.add_argument("--out-dir", type=Path, default=RESULTS)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--name", default="ewma")
    args = ap.parse_args()
    out_dir = args.out_dir / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    timing = {}
    for system in SYSTEMS:
        t0 = time.time()
        tids = np.load(args.cache_dir / system / "template_ids.npy")
        n_win = len(tids) // WINDOW
        w_tids = tids[: n_win * WINDOW].reshape(n_win, WINDOW).astype(np.int64)
        n_tpl = int(w_tids.max()) + 1
        mean = np.zeros(n_tpl)
        var = np.zeros(n_tpl)
        ws, ts, cs, qs = [], [], [], []
        a = args.alpha
        for w in range(n_win):
            u, c = np.unique(w_tids[w], return_counts=True)
            sd = np.sqrt(var[u])
            q = np.zeros((u.size, 9), dtype=np.float32)
            q[:, 0] = np.maximum(mean[u] - Z90 * sd, 0)
            q[:, 4] = mean[u]
            q[:, 8] = mean[u] + Z90 * sd
            ws.append(np.full(u.size, w, dtype=np.int32))
            ts.append(u.astype(np.int32))
            cs.append(c.astype(np.int32))
            qs.append(q)
            # Update all templates: absent ones decay toward zero.
            x = np.zeros(n_tpl)
            x[u] = c
            d = x - mean
            mean += a * d
            var = (1 - a) * (var + a * d * d)
        np.savez_compressed(
            out_dir / f"{system}.npz",
            window=np.concatenate(ws), tid=np.concatenate(ts),
            count=np.concatenate(cs), q=np.concatenate(qs),
        )
        timing[system] = {"n_windows": n_win, "wall_seconds": time.time() - t0}
        print(system, timing[system], flush=True)
    (out_dir / "meta.json").write_text(json.dumps(
        {"model": f"EWMA alpha={args.alpha}", "context": None, "horizon": 1, "timing": timing}, indent=2))


if __name__ == "__main__":
    main()
