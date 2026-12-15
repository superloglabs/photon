# Photon vs. other models

This folder compares Superlog Photon 1.0 with:

- **Claude Opus**, the frontier LLM baseline from the paper.
- **Grafana O11y-1 Flash**, Grafana's open-weights observability model (a fine-tune of Qwen3.8-27B), with thinking off, medium and high.
- **Qwen3.8-27B**, the base model of O11y-1 Flash, in the same three settings.
- **Datadog Toto 2.0** (22M and 313M), Datadog's open-weights time-series model, applied to per-template log volume.
- **EWMA**, a plain moving-average volume forecast, as a control for Toto.

All numbers are in [`RESULTS.md`](RESULTS.md), generated from the files in [`results/`](results/).

**Each LLM and Toto setting was run once.** The LLMs were sampled at temperature 1.0 (the servers' default), so a repeat run will give somewhat different numbers. See [Caveats](#caveats).

## Protocol

The same stream and investigator as the paper's cross-system check ([`reproduction/verify_loo.py`](../../reproduction/verify_loo.py)):

- BGL, Liberty, Spirit and Thunderbird, 29.7M lines, built by [`reproduction/prepare_hpc.py`](../../reproduction/prepare_hpc.py).
- 100-line windows. 6,011 templates per system, 4,843 unique after removing duplicates across systems.
- The investigator is the exact oracle: it says whether a template is a real fault.
- Metrics: mean F1 over the four systems, recall, window false-discovery rate (share of alerts that are false), investigator calls and benign calls (calls on templates that turn out not to be faults).

Each baseline gives one score per template (LLMs) or per template and window (Toto). The stream is then replayed two ways ([`common.py`](common.py), [`eval_toto.py`](eval_toto.py)):

- **Alone:** a window alerts when any template scores at or above the threshold. Every template that fires costs one investigator call.
- **With the 1-strike verdict cache** (the loop Photon runs in): a template confirmed as a fault always alerts, a confirmed benign template is muted, and each window spends at most one new call, on its highest-scoring unjudged template.

### LLMs

Each LLM scores every unique template 0-100 with the paper's Opus prompt, 60 templates per call ([`eval_llm.py`](eval_llm.py)). System names are not sent. The threshold grid is 60-85; the headline rows use the paper's Opus thresholds (65 with the cache, 70 alone), and `RESULTS.md` also lists each model's best threshold.

| Model | Setting | Weights | Server | Hardware |
| --- | --- | --- | --- | --- |
| Claude Opus | default | API | `claude -p --model opus` (Claude Code CLI) | Anthropic API |
| Grafana O11y-1 Flash | thinking off | `grafanalabs/o11y-1-flash-gguf`, Q8_0 | llama.cpp 1.1.1 `llama-server` | Apple M5 Max |
| Grafana O11y-1 Flash | thinking medium, high | `grafanalabs/o11y-1-flash-fp8` | vLLM 0.34.0 ([`modal_vllm_server.py`](modal_vllm_server.py)) | 1x NVIDIA RTX PRO 6000 on Modal |
| Qwen3.8-27B | thinking off | `ggml-org/Qwen3.8-27B-GGUF`, Q8_0 | llama.cpp 1.1.1 `llama-server` | Apple M5 Max |
| Qwen3.8-27B | thinking medium, high | `Qwen/Qwen3.8-27B-FP8` | vLLM 0.34.0 | 1x NVIDIA RTX PRO 6000 on Modal |

Thinking is set through `chat_template_kwargs`: `enable_thinking: false` for off, `reasoning_effort` for medium and high. The base Qwen chat template accepts `low`, `medium` and `xhigh` only, and O11y-1 Flash maps `high` to `xhigh`, so "high" means `xhigh` for both. vLLM ran with Grafana's tested flags: `--reasoning-parser qwen3`, MTP speculative decoding, 64K context.

llama-server command for the "off" rows:

```bash
llama-server -m O11y-1-Flash-Q8_0.gguf --jinja -ngl 999 -fa on -c 131072 -np 4 --port 8088
```

### Datadog Toto

Toto forecasts metric time series and does not read log text, so it is applied the way volume-based log monitors work ([`forecast_toto.py`](forecast_toto.py)):

- Each template becomes a series of its line counts per 100-line window.
- Every 32 windows, Toto forecasts the next 32 from the previous 1,024 windows only. A template with no lines in the context is forecast as zero, so a new template is a spike from zero.
- Spike score: `z = (count - q90) / max(q90 - q10, 1)`, using Toto's 0.1 and 0.9 quantiles.
- tau is swept over 0-100. The headline rows use the tau with the best mean F1; `RESULTS.md` also shows tau chosen on the other three systems.

The EWMA control ([`forecast_ewma.py`](forecast_ewma.py), alpha 0.05) replaces Toto's forecast with a moving mean and standard deviation, and is scored the same way.

## Results

With the verdict cache:

| Method | Mean F1 | Investigator calls | Benign calls | Window FDR |
| --- | ---: | ---: | ---: | ---: |
| **Superlog Photon 1.0** | **0.9894** | **152** | **102** | **0.23%** |
| Claude Opus (thr 65) | 0.9893 | 555 | 473 | 0.64% |
| Qwen3.8-27B, thinking medium (thr 65) | 0.9935 | 672 | 591 | 0.84% |
| Qwen3.8-27B, thinking high (thr 65) | 0.9895 | 732 | 647 | 0.94% |
| Grafana O11y-1 Flash, thinking high (thr 65) | 0.9735 | 773 | 682 | 1.02% |
| Grafana O11y-1 Flash, thinking off (thr 65) | 0.9648 | 672 | 598 | 0.99% |
| Grafana O11y-1 Flash, thinking medium (thr 65) | 0.7905 | 760 | 680 | 1.28% |
| Datadog Toto 2.0 313M (tau 5) | 0.9833 | 1,036 | 992 | 1.65% |
| Datadog Toto 2.0 22M (tau 5) | 0.9832 | 1,039 | 995 | 1.65% |

Alone, without the cache:

| Method | Mean F1 | Investigator calls | Benign calls | Window FDR |
| --- | ---: | ---: | ---: | ---: |
| Claude Opus (thr 70) | 0.8544 | 690 | 594 | 22.63% |
| Grafana O11y-1 Flash, thinking off (thr 70) | 0.8123 | 1,045 | 944 | 27.37% |
| Grafana O11y-1 Flash, thinking high (thr 70) | 0.7959 | 1,221 | 1,102 | 29.74% |
| Datadog Toto 2.0 313M (tau 0) | 0.4779 | 6,011 | 5,872 | 60.58% |

Latency:

| Method | Hardware | Per new template | Per 100 lines |
| --- | --- | ---: | ---: |
| Superlog Photon 1.0 | 1 CPU core | 6-11 ms | 0.084 ms |
| Datadog Toto 2.0 22M | 1 CPU core | n/a | 6.8 ms |
| Datadog Toto 2.0 313M | 1 CPU core | n/a | 43.5 ms |
| Grafana O11y-1 Flash, thinking off | Apple M5 Max GPU | 0.40 s | 2.33 s |
| Grafana O11y-1 Flash, thinking high | RTX PRO 6000 | 2.65 s | 11.95 s |
| Claude Opus | API | 4.74 s | 5.34 s |

What the numbers show:

- In the cached loop, Photon matches the best LLMs on F1 with 3.7-5.1x fewer investigator calls and the lowest false-alarm rate.
- Qwen3.8-27B at thinking medium has slightly higher F1 (0.9935) with 4.4x Photon's calls. At high it ties Photon (0.9895) with 4.8x the calls.
- With thinking on, Grafana O11y-1 Flash scores below its base model. With thinking off it scores above it, mostly because of one Liberty template (see Caveats).
- Toto alone flags every template, because each new template is a spike from zero. With the cache it reaches F1 0.983 with 6.8x Photon's calls. The 313M model scores the same as 22M, and the EWMA control is close behind, so the limit is the volume signal rather than the forecaster.

## Caveats

- **Single runs at temperature 1.0.** Each LLM setting was scored once. Template scores, and the F1 that follows from them, vary between runs. We have not measured that spread yet.
- **One Liberty template dominates.** `pbs_mom: Bad file descriptor (<*>) in wait_request, select failed` appears in 95% of Liberty's faulty windows. A model that scores it below the threshold gets Liberty F1 near 0.20 and mean F1 near 0.79. That is what happened to O11y-1 Flash at medium (score 55) and Qwen3.8-27B with thinking off (score 60) at threshold 65. These two rows mostly measure this one template.
- **Thresholds were chosen on the test data.** The LLM thresholds come from the paper's Opus runs on these four systems, and the Toto tau is picked by best mean F1. Both favor the baselines. Photon's threshold is not tuned per system.
- **O11y-1 Flash's chat template adds Grafana instructions.** The template shipped with O11y-1 Flash adds a system prompt about Grafana tools (PromQL, dashboards) to every request. We used it as shipped.
- **Latency is measured differently per method.** Photon and Toto are timed per window on one CPU core. LLM latency is the median of 5 direct calls on the listed hardware, one template or one 100-line window as a yes/no question. Opus latency includes the Claude Code CLI start-up. Toto's CPU figure is the cost of one forecast per 32 windows, amortized, at each system's mean number of active templates.
- **The investigator is an oracle.** As in the paper, every investigator answer is correct.

## Reproducing

Build the template cache first, as in [`reproduction/README.md`](../../reproduction/README.md):

```bash
python reproduction/prepare_hpc.py --raw-dir data/raw --cache-dir data/cache
```

Check the committed results from the committed score caches, with no model calls:

```bash
python benchmarks/competitors/eval_llm.py --cache-dir data/cache --label opus --backend claude-cli --offline
python benchmarks/competitors/eval_llm.py --cache-dir data/cache --label o11y-1-flash-fp8-modal --thinking high --offline
python benchmarks/competitors/compare.py
```

`--offline` replays the stream from `results/llm/<tag>_scores_cache.json` and exits non-zero if the result differs from `results/llm/<tag>_results.json`.

Score again with a model (this replaces the committed files):

```bash
# Local llama-server
python benchmarks/competitors/eval_llm.py --cache-dir data/cache --label o11y-1-flash-q8-mac --thinking off

# vLLM on Modal: deploy one app per setting, then point the eval at it
BENCH_MODEL=o11y uvx modal run benchmarks/competitors/modal_vllm_server.py::download
BENCH_MODEL=o11y BENCH_SETTING=high uvx modal deploy benchmarks/competitors/modal_vllm_server.py
BENCH_API_KEY=... benchmarks/competitors/run_modal_setting.sh o11y high https://<app-url> data/cache
```

Delete the matching `*_scores_cache.json` first for a fresh run; otherwise only missing templates are scored.

Toto (needs Python 3.12+ and Datadog's `toto-2` package; the forecasts are about 230 MB and are not committed):

```bash
python benchmarks/competitors/forecast_toto.py --cache-dir data/cache --model 22m --device cpu
python benchmarks/competitors/eval_toto.py --cache-dir data/cache --model 22m
python benchmarks/competitors/forecast_ewma.py --cache-dir data/cache
python benchmarks/competitors/eval_toto.py --cache-dir data/cache --model ewma
```

## Files

- `common.py`: dataset loading, template deduplication, stream replay.
- `eval_llm.py`: LLM scoring and replay.
- `modal_vllm_server.py`, `run_modal_setting.sh`: vLLM on Modal for the medium and high settings.
- `forecast_toto.py`, `forecast_ewma.py`, `eval_toto.py`: Toto and the EWMA control.
- `compare.py`: builds `RESULTS.md`.
- `results/llm/`: per-setting results and the per-template scores each model gave.
- `results/toto/`: Toto and EWMA results, forecast settings and timings, and single-core latency.
