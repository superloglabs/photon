"""LLM baseline: an LLM scores each template 0-100, then the stream is replayed.

1. Score the 4,843 unique templates of BGL, Liberty, Spirit and Thunderbird,
   60 per call, with one fixed prompt (below). Scores are cached per template
   text in results/llm/<tag>_scores_cache.json, so a rerun only scores what is
   missing.
2. Zero-shot ranking: AUROC / AP of the scores against the template oracle.
3. Stream replay (common.replay_scores), zero-shot and with the 1-strike
   verdict cache, at thresholds 60-85.
4. Direct latency: 5 single-template calls and 5 100-line window calls.

Backends:
  --backend openai      any OpenAI-compatible server (llama-server, vLLM)
  --backend claude-cli  `claude -p --model opus` (how the Opus row was run)

Examples:
  # Rescore from the committed caches, no model calls (checks the tables):
  python benchmarks/competitors/eval_llm.py --cache-dir data/cache \
      --label o11y-1-flash-fp8-modal --thinking high --offline --skip-latency

  # Grafana O11y-1 Flash on a local llama-server, thinking off:
  python benchmarks/competitors/eval_llm.py --cache-dir data/cache \
      --label o11y-1-flash-q8-mac --thinking off --endpoint http://127.0.0.1:8088

  # Same model on a vLLM server (see modal_vllm_server.py):
  BENCH_API_KEY=... python benchmarks/competitors/eval_llm.py --cache-dir data/cache \
      --label o11y-1-flash-fp8-modal --thinking high --endpoint https://<host> \
      --model grafanalabs/o11y-1-flash-fp8 --workers 16
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from common import RESULTS, SYSTEMS, compute_oracle_table, global_templates, load_all, replay_scores, summarize

SCORE_PROMPT_HEAD = (
    "Score each masked system log template (<*>=variable, <0>=literal zero) for operational anomaly/fault severity "
    "on an integer scale 0-100:\n"
    "0-15 = normal/cron/session/status/boot/empty;\n"
    "20-40 = benign notice/corrected hardware error/zero counter;\n"
    "45-65 = non-fatal warning/auth-denied/retry/client error;\n"
    "70-85 = serious error/crash/OOM/IO/disk/network failure;\n"
    "90-100 = critical/fatal/kernel-panic/uncorrectable-hardware/node-halt.\n"
    "Reply ONLY with lines formatted as `id:score` (one line per input id, no prose or markdown)."
)
THRESHOLDS = range(60, 90, 5)


class OpenAIClient:
    def __init__(self, endpoint: str, thinking: str, max_tokens: int, model: str):
        self.url = endpoint.rstrip("/") + "/v1/chat/completions"
        self.model = model
        self.thinking = thinking
        self.max_tokens = max_tokens
        self.api_key = os.environ.get("BENCH_API_KEY", "")

    def chat(self, prompt: str, timeout: int = 3600) -> tuple[str, float, dict]:
        # The Qwen3.8 chat templates accept low/medium/xhigh. O11y-1 Flash maps "high" to "xhigh";
        # the base Qwen template rejects "high", so send "xhigh" to both.
        effort = "xhigh" if self.thinking == "high" else self.thinking
        kwargs = {"enable_thinking": False} if self.thinking == "off" else {"reasoning_effort": effort}
        body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": self.max_tokens, "chat_template_kwargs": kwargs}
        if self.model:
            body["model"] = self.model
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers=headers)
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
        ms = (time.perf_counter() - t0) * 1000.0
        return d["choices"][0]["message"].get("content") or "", ms, d.get("usage", {})


class ClaudeCliClient:
    def __init__(self, model: str):
        self.model = model or "opus"

    def chat(self, prompt: str, timeout: int = 120) -> tuple[str, float, dict]:
        t0 = time.perf_counter()
        r = subprocess.run(
            ["claude", "-p", "--model", self.model, "--tools", "", "--no-session-persistence", prompt],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        if r.returncode != 0:
            raise RuntimeError(f"claude rc={r.returncode}: {r.stderr[:200]}")
        return r.stdout, ms, {}


def fmt_lines(items: list[tuple[int, str]]) -> str:
    return "\n".join(f"{gid}: {(txt.strip() if txt and txt.strip() else '(empty)')[:200]}" for gid, txt in items)


def score_batch(client, batch: list[tuple[int, str]], stats: dict, max_retries: int = 3) -> dict[int, int]:
    expected = {gid for gid, _ in batch}
    parsed: dict[int, int] = {}
    for attempt in range(max_retries):
        rem = [(g, t) for g, t in batch if g not in parsed]
        if not rem:
            break
        try:
            out, ms, usage = client.chat(SCORE_PROMPT_HEAD + "\n\n" + fmt_lines(rem))
            stats["calls"] += 1
            stats["ms"] += ms
            stats["prompt_tokens"] += usage.get("prompt_tokens", 0)
            stats["completion_tokens"] += usage.get("completion_tokens", 0)
            for m in re.finditer(r"^\s*(\d+)\s*:\s*(\d{1,3})\b", out, re.M):
                gid = int(m.group(1))
                if gid in expected:
                    parsed[gid] = max(0, min(100, int(m.group(2))))
        except Exception as e:  # noqa: BLE001
            print(f"  [retry {attempt + 1}] batch error: {e}", flush=True)
            time.sleep(2.0)
    # Ids still unparsed are not cached, so a rerun retries them.
    stats["unparsed"] += len(expected) - len(parsed)
    return parsed


def measure_latency(client, datasets: dict) -> dict:
    print("\n=== Direct latency (5 single-template + 5 100-line windows) ===", flush=True)
    single, win = [], []
    for s in ("bgl", "liberty", "spirit", "thunderbird", "bgl"):
        tpl = datasets[s].templates[min(10, len(datasets[s].templates) - 1)]
        p = (
            "Rate this masked log template severity 0-100 (0=normal, 100=critical fatal fault). "
            f"Reply ONLY with one integer 0-100.\nLog: {tpl[:200]}"
        )
        _, ms, _ = client.chat(p)
        single.append(ms)
        print(f"  single-tpl ({s:11s}): {ms:.0f} ms", flush=True)
    for s in ("bgl", "liberty", "spirit", "thunderbird", "bgl"):
        ds = datasets[s]
        wt, _ = ds.window_arrays(window_size=100, step_size=100)
        lines = "\n".join(ds.templates[int(t)][:120] for t in wt[10])
        p = f"Is this 100-line system log window anomalous (contains a real fault/crash)? Reply ONLY Yes or No.\n\n{lines}"
        _, ms, _ = client.chat(p)
        win.append(ms)
        print(f"  100-line win ({s:11s}): {ms:.0f} ms", flush=True)

    def summ(xs):
        return {"mean_ms": round(float(np.mean(xs)), 1), "median_ms": round(float(np.median(xs)), 1), "samples_ms": [round(x, 1) for x in xs]}

    return {"single_template_ms": summ(single), "window_100lines_ms": summ(win)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", type=Path, required=True, help="template cache from reproduction/prepare_hpc.py")
    ap.add_argument("--label", required=True)
    ap.add_argument("--backend", default="openai", choices=["openai", "claude-cli"])
    ap.add_argument("--endpoint", default="http://127.0.0.1:8088")
    ap.add_argument("--model", default="", help="model name to send (vLLM needs it; claude-cli default: opus)")
    ap.add_argument("--thinking", default="off", choices=["off", "low", "medium", "high"], help="openai backend only")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=60)
    ap.add_argument("--max-tokens", type=int, default=0, help="0 = 2048 without thinking, 32768 with")
    ap.add_argument("--skip-latency", action="store_true")
    ap.add_argument("--offline", action="store_true", help="use only the score cache; fail if a template is missing")
    ap.add_argument("--out-dir", type=Path, default=RESULTS / "llm")
    args = ap.parse_args()

    if args.backend == "claude-cli":
        client = ClaudeCliClient(args.model)
        tag = args.label
    else:
        max_tokens = args.max_tokens or (2048 if args.thinking == "off" else 32768)
        client = OpenAIClient(args.endpoint, args.thinking, max_tokens, args.model)
        tag = f"{args.label}_think-{args.thinking}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_file = args.out_dir / f"{tag}_scores_cache.json"
    out_file = args.out_dir / f"{tag}_results.json"

    t0 = time.perf_counter()
    datasets = load_all(args.cache_dir)
    unique, sys_gids = global_templates(datasets)
    print(f"[{tag}] unique templates: {len(unique)}", flush=True)

    score_cache: dict[str, int] = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    todo = [(g, t) for g, t in enumerate(unique) if t not in score_cache]
    if args.offline and todo:
        raise SystemExit(f"--offline: {len(todo)} templates missing from {cache_file}")
    batches = [todo[i : i + args.batch_size] for i in range(0, len(todo), args.batch_size)]
    print(f"Scoring {len(todo)} templates in {len(batches)} batches ({args.workers} workers)...", flush=True)

    stats = {"calls": 0, "ms": 0.0, "prompt_tokens": 0, "completion_tokens": 0, "unparsed": 0}
    t_score = time.perf_counter()
    if batches:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(score_batch, client, b, stats) for b in batches]
            for done, fut in enumerate(as_completed(futs), 1):
                for gid, sc in fut.result().items():
                    score_cache[unique[gid]] = sc
                cache_file.write_text(json.dumps(score_cache))
                print(f"  {done:3d}/{len(batches)} batches | {time.perf_counter() - t_score:7.0f}s | unparsed={stats['unparsed']}", flush=True)
    scoring_wall_s = time.perf_counter() - t_score
    unscored = [t for t in unique if t not in score_cache]
    if len(unscored) > 0.01 * len(unique):
        raise SystemExit(f"{len(unscored)} templates unscored after retries; rerun to retry them")
    scores_all = {t: score_cache.get(t, 50) for t in unique}  # under 1% unparsed: neutral 50, not cached

    latency = None if (args.skip_latency or args.offline) else measure_latency(client, datasets)

    def sys_scores(s: str) -> np.ndarray:
        return np.array([scores_all[unique[g]] for g in sys_gids[s]], dtype=np.float32)

    print(f"\n=== {tag} (4 systems, 29.7M lines) ===", flush=True)
    ranking = {}
    for s in SYSTEMS:
        orc = compute_oracle_table(datasets[s])[0]
        sc = sys_scores(s)
        ranking[s] = {"auroc": float(roc_auc_score(orc, sc)), "ap": float(average_precision_score(orc, sc))}
        print(f"  ranking {s:11s} AUROC={ranking[s]['auroc']:.4f} AP={ranking[s]['ap']:.4f}", flush=True)

    stream = {}
    for name, use_cache in (("zeroshot", False), ("triage_cache", True)):
        for thr in THRESHOLDS:
            by_s = {s: replay_scores(datasets[s], sys_scores(s), thr, use_cache) for s in SYSTEMS}
            mode = f"{name}_thr{thr}"
            stream[mode] = {"per_target": by_s, "summary": summarize(by_s)}
            sm = stream[mode]["summary"]
            print(
                f"  [{mode:20s}] F1={sm['mean_f1']:.4f} R={sm['mean_recall']:.4f} "
                f"WinFDR={sm['mean_win_fdr'] * 100:5.2f}% calls={sm['total_calls']} (FP={sm['total_fp_calls']})",
                flush=True,
            )

    if args.offline and out_file.exists():
        # Compare with the committed results instead of overwriting them.
        ref = json.loads(out_file.read_text())["stream_eval"]
        ref = {k.removeprefix("opus_"): v for k, v in ref.items()}
        bad = [m for m in stream if m in ref and (
            abs(stream[m]["summary"]["mean_f1"] - ref[m]["summary"]["mean_f1"]) > 1e-9
            or stream[m]["summary"]["total_calls"] != ref[m]["summary"]["total_calls"])]
        print(f"\nmatches {out_file.name}: {not bad}" + (f" (differs: {bad})" if bad else ""))
        raise SystemExit(1 if bad else 0)

    out = {
        "label": args.label,
        "backend": args.backend,
        "thinking": args.thinking if args.backend == "openai" else "default",
        "model": args.model,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "scoring": {**stats, "wall_s": round(scoring_wall_s, 1)},
        "latency": latency,
        "zeroshot_ranking": ranking,
        "stream_eval": stream,
        "n_unique_templates_scored": len(unique),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    out_file.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {out_file}")


if __name__ == "__main__":
    main()
