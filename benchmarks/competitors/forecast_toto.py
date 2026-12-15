"""Stage 1 of the Datadog Toto baseline: causal per-template volume forecasts.

Each template becomes a series of its line counts per 100-line window. Every
`horizon` windows, Toto forecasts the next `horizon` windows for each template
from the previous `context` windows only. Templates with no lines in the
context are forecast as zero.

Run in a Python 3.12+ environment with Datadog's toto-2 package installed:
    python benchmarks/competitors/forecast_toto.py --cache-dir data/cache --model 22m

Writes <out-dir>/<model>/<system>.npz with one row per (window, template
present in that window): window index, template id, count, and the 9 forecast
quantiles (0.1..0.9). Stage 2 (eval_toto_baseline.py) replays the stream.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from toto2 import Toto2Model

RESULTS = Path(__file__).resolve().parent / "results" / "toto"
SYSTEMS = ["bgl", "liberty", "spirit", "thunderbird"]
WINDOW = 100


def window_counts(cache: Path, system: str) -> tuple[np.ndarray, np.ndarray]:
    tids = np.load(cache / system / "template_ids.npy")
    n_win = len(tids) // WINDOW
    w_tids = tids[: n_win * WINDOW].reshape(n_win, WINDOW).astype(np.int64)
    n_tpl = int(w_tids.max()) + 1
    counts = np.zeros((n_win, n_tpl), dtype=np.uint16)
    rows = np.repeat(np.arange(n_win), WINDOW)
    np.add.at(counts, (rows, w_tids.ravel()), 1)
    return counts, w_tids


def forecast_system(model, device, cache: Path, system: str, context: int, horizon: int, batch: int) -> dict:
    counts, _ = window_counts(cache, system)
    n_win, n_tpl = counts.shape
    present = counts > 0
    # One row per (window, template present), sorted by window then template.
    w_idx, t_idx = np.nonzero(present)
    row_start = np.searchsorted(w_idx, np.arange(n_win + 1))
    q = np.zeros((w_idx.size, 9), dtype=np.float32)  # zero forecast unless filled
    t_model = 0.0
    n_calls = 0
    n_series = 0
    t0 = time.time()
    for s in range(0, n_win, horizon):
        e = min(s + horizon, n_win)
        lo = max(0, s - context)
        ctx = counts[lo:s]
        if ctx.shape[0] == 0:
            continue  # first block: no history, forecast stays zero
        need = present[s:e].any(axis=0) & (ctx > 0).any(axis=0)
        idx = np.flatnonzero(need)
        if idx.size == 0:
            continue
        L = ctx.shape[0]
        missing = L < context
        for b in range(0, idx.size, batch):
            sel = idx[b : b + batch]
            x = np.zeros((sel.size, 1, context), dtype=np.float32)
            m = np.zeros((sel.size, 1, context), dtype=bool)
            x[:, 0, context - L :] = ctx[:, sel].T
            m[:, 0, context - L :] = True
            xt = torch.from_numpy(x).to(device)
            inp = {
                "target": xt,
                "target_mask": torch.from_numpy(m).to(device),
                "series_ids": torch.zeros(sel.size, 1, dtype=torch.long, device=device),
            }
            tm = time.time()
            with torch.no_grad():
                out = model.forecast(inp, horizon=horizon, decode_block_size=None, has_missing_values=missing)
            out = out[:, :, 0, : e - s].float().cpu().numpy()  # (9, B, h)
            t_model += time.time() - tm
            n_calls += 1
            n_series += sel.size
            r0, r1 = row_start[s], row_start[e]
            rw, rt = w_idx[r0:r1], t_idx[r0:r1]
            pos = np.full(n_tpl, -1, dtype=np.int64)
            pos[sel] = np.arange(sel.size)
            hit = pos[rt] >= 0
            q[r0:r1][hit] = out[:, pos[rt[hit]], rw[hit] - s].T
        if (s // horizon) % 200 == 0:
            print(f"  {system} {s}/{n_win} windows, {time.time() - t0:.0f}s", flush=True)

    return {
        "arrays": {
            "window": w_idx.astype(np.int32),
            "tid": t_idx.astype(np.int32),
            "count": counts[w_idx, t_idx].astype(np.int32),
            "q": np.clip(q, 0, None),
        },
        "timing": {
            "n_windows": int(n_win),
            "n_forecast_calls": n_calls,
            "n_series_forecast": n_series,
            "model_seconds": t_model,
            "wall_seconds": time.time() - t0,
            "ms_per_100_lines": 1000 * t_model / n_win,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True, help="template cache from reproduction/prepare_hpc.py")
    ap.add_argument("--out-dir", type=Path, default=RESULTS)
    ap.add_argument("--model", default="22m", help="4m | 22m | 313m | 1B | 2.5B")
    ap.add_argument("--context", type=int, default=1024, help="windows of history")
    ap.add_argument("--horizon", type=int, default=32, help="windows per forecast block")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--systems", nargs="+", default=SYSTEMS)
    args = ap.parse_args()

    out_dir = args.out_dir / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    model = Toto2Model.from_pretrained(f"Datadog/Toto-2.0-{args.model}").to(args.device).eval()
    meta = {"model": f"Datadog/Toto-2.0-{args.model}", **{k: v for k, v in vars(args).items() if k not in ("systems", "cache_dir", "out_dir")}}
    timings = {}
    for system in args.systems:
        print(f"[{args.model}] {system}", flush=True)
        r = forecast_system(model, args.device, args.cache_dir, system, args.context, args.horizon, args.batch)
        np.savez_compressed(out_dir / f"{system}.npz", **r["arrays"])
        timings[system] = r["timing"]
        print(f"  done: {r['timing']}", flush=True)
        (out_dir / "meta.json").write_text(json.dumps({**meta, "timing": timings}, indent=2))


if __name__ == "__main__":
    main()
