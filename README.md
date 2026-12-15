# Superlog Photon 1.0

Photon is a small open-weights model that finds anomalies in log streams on one CPU core. It reads raw log lines in 100-line windows, flags anomalous windows, and names the log template behind each alert. It is built to sit in front of an investigator (an LLM agent or an on-call engineer) that checks each suspect template once and answers fault or benign. Photon learns from those answers as it runs, from the first line of a system it has never seen.

- Weights: [huggingface.co/superloglabs/photon-1.0](https://huggingface.co/superloglabs/photon-1.0) (Apache-2.0)
- Paper: [`paper/photon_paper.pdf`](paper/photon_paper.pdf)
- Model card: [`MODEL_CARD.md`](MODEL_CARD.md)

## Quickstart

Python ≥ 3.10 and a C compiler (Linux or macOS).

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple  # optional: CPU-only torch
pip install git+https://github.com/superloglabs/photon
python -m photon_runtime build-masker      # compiles the C log masker
```

Try it on a synthetic log with an injected database outage (weights download on first run, about 180 MB):

```bash
git clone https://github.com/superloglabs/photon && cd photon
python examples/quickstart.py --auto
```

On your own logs:

```bash
python -m photon_runtime detect app.log                       # one JSON line per alert
python -m photon_runtime detect --verdicts verdicts.json app.log
```

```python
from photon_runtime import PhotonDetector

det = PhotonDetector.from_pretrained("superloglabs/photon-1.0")   # one thread by default

def investigator(template: str) -> bool | None:
    ...  # ask an LLM agent or a person: is this log template a real fault?

lines = (ln.rstrip("\n") for ln in open("app.log"))
for res in det.run(lines, investigator=investigator):
    if res.is_alert:
        print(res.index, res.score, res.suspects[0].template)
```

If each line starts with fixed columns such as a timestamp and host, pass `header_fields=N` (or `--header-fields N`) to drop them.

## How it works

1. A C masker turns each line into a template by replacing numbers, IDs, IPs, paths and dates with `<*>`, keeping literal zeros as `<0>`.
2. The first time a template appears, a 33.4M-parameter encoder fine-tuned from `bge-small-en-v1.5` scores it, using severity and fault labels produced offline by Qwen3-8B. The score is cached; repeats are a dictionary lookup.
3. Each window's score combines the cached score, an online Ridge model over embeddings and n-grams, similarity to templates already judged, and repetition within the window. The alert threshold rises after false alarms.
4. Each new suspect template goes to the investigator once. The verdict is cached and updates the model before the next window.

In total the model has 44.0M parameters (FP32, 179 MB).

## Results

From the paper. The investigator is simulated with ground-truth labels; see the caveats below.

| Setting | Result |
| --- | --- |
| BGL, Liberty, Spirit, Thunderbird (29.7M lines), each tested with a model trained on the other three | 0.9894 mean F1, 0.23% window false-discovery rate, 152 investigator calls for 6,011 templates |
| Same loop with Claude Opus scoring templates instead of Photon | 0.9893 mean F1 with 555 calls |
| Released model, frozen, on 90 held-out RCAEval RE3 microservice fault cases | 73/90 cases detected (81.1%), median 16 s after fault injection, 2.7 calls per case |
| Speed on one thread (Apple M5 Max), windows of already-seen templates | 0.065-0.106 ms per 100 lines |
| Speed on one thread, end to end including new templates | 102k-426k lines/s on HPC logs; 1.1k-1.4k lines/s on logs with JSON payloads |

Caveats, all covered in the paper and model card:

- **The numbers assume an investigator that answers correctly.** With 5% of verdicts flipped, mean F1 drops to 0.86, because verdicts are cached permanently.
- **Without an investigator** Photon runs zero-shot: it still alerts and names suspects, but does not adapt, and an unjudged suspect keeps alerting.
- **Claude Opus ranks templates better zero-shot.** Photon matches it only inside the feedback loop, with fewer calls.
- **On RCAEval, a keyword filter in the same loop has higher window-level F1** (0.583 vs. 0.476) using 2.3x more calls.
- **The released model was trained on all four HPC logs,** so its scores there are in-sample. The cross-system numbers come from the four leave-one-out checkpoints in the weights repo; RCAEval is the held-out test of the released model.
- **Throughput depends on how often new templates appear.** Each new template costs 6-11 ms; logs with payloads or IDs the masker misses are slow, and the template cache is never evicted in 1.0.

## Reproducing the paper's numbers

[`reproduction/`](reproduction/README.md) rebuilds the evaluation from public data and the released weights:
`verify_loo.py` (leave-one-out results), `verify_rcaeval.py` (RCAEval results), `benchmark.py` (speed).

## Comparison with other models

[`benchmarks/competitors/`](benchmarks/competitors/README.md) runs Claude Opus, Grafana O11y-1 Flash, its base model Qwen3.8-27B, and Datadog Toto 2.0 on the same stream and investigator loop, with scripts, per-template scores and results. Each of those settings is a single run.

## License

Code and weights: Apache-2.0 ([`LICENSE`](LICENSE)). Third-party notices: [`NOTICE`](NOTICE).

## Citation

```bibtex
@misc{photon2026,
  title  = {Superlog Photon 1.0: Matching Frontier LLM Accuracy in Log Anomaly Detection at 65,000{$\times$} Lower Latency on CPU},
  author = {Shishaev, Arseniy and Magnante, Nicol{\`o}},
  year   = {2026},
  url    = {https://github.com/superloglabs/photon}
}
```
