# Reproducing the paper's numbers

These scripts check the released weights against the paper. Each prints the paper's value next to its own and exits non-zero on a mismatch. Install the package first (`pip install -e .` from the repo root, plus `pandas` for RCAEval).

The fold checkpoints and the release model are downloaded from `superloglabs/photon-1.0` unless you pass `--model <local dir>`.

## 1. Cross-system results (paper Table 2)

Needs the four HPC logs collected by Oliner and Stearley (DSN 2007), placed under one directory:

| File | Source |
| --- | --- |
| `BGL/BGL.log` | LogHub, https://github.com/logpai/loghub (BGL) |
| `Thunderbird.tar.gz` | LogHub (Thunderbird) |
| `liberty2.gz`, `spirit2.gz` | USENIX Computer Failure Data Repository, HPC4 data |

These logs are distributed by LogHub and CFDR under their own terms; they are not part of this repository.

```bash
python reproduction/prepare_hpc.py --raw-dir data/raw --cache-dir data/cache   # masks 29.7M lines
python reproduction/verify_loo.py --cache-dir data/cache
```

`prepare_hpc.py` uses lines 40,000,000-49,999,999 of Liberty, the first 5M lines of Spirit and the first 10M of Thunderbird, and checks line and anomaly counts. `verify_loo.py` runs each leave-one-out fold checkpoint on its held-out system with an exact oracle. Expected: mean F1 0.9894, 152 investigator calls (`expected/loo.json`).

## 2. Held-out microservice faults (paper Table 5)

Needs the 90 RE3 cases of RCAEval (MIT), from Hugging Face:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('phamquiluan/RCAEval', repo_type='dataset', allow_patterns='re3*', local_dir='data/rcaeval')"
python reproduction/verify_rcaeval.py --data-dir data/rcaeval                    # masker used for the paper
python reproduction/verify_rcaeval.py --data-dir data/rcaeval --masker runtime   # released C masker
```

Expected: 73/90 cases detected, 2.7 calls per case (`expected/rcaeval_re3.json`). Encoding the 176k templates takes about 20 minutes on 8 threads of an Apple M5 Max.

## 3. Speed

```bash
python reproduction/benchmark.py --raw-dir data/raw --rcaeval-dir data/rcaeval
```

Single thread, end to end. Results depend on the CPU; the paper's numbers are from one Apple M5 Max core.

## Contents

- `photon_repro/`: the research code the checks need (data caches, online evaluator, the v4 adapter as used in the paper). The runtime in `photon_runtime/` is an equivalent streaming port; `tests/test_runtime.py` checks that both make the same decisions.
- `expected/`: the paper's values.
