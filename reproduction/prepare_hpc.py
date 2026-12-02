"""Build the masked HPC log caches used by verify_loo.py.

Expects the raw files under --raw-dir (see reproduction/README.md for where to get them):
  BGL/BGL.log, liberty2.gz, spirit2.gz, Thunderbird.tar.gz

Writes per system to --cache-dir/<system>/: template_ids.npy, line_labels.npy, templates.json, meta.json,
template_levels.json (BGL: dominant structured level per template; other systems: NONE).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from photon_repro.data import DATASET_SPECS, build_cache, load_dataset  # noqa: E402

BGL_LEVELS = {"INFO", "WARNING", "ERROR", "SEVERE", "FATAL", "FAILURE"}


def bgl_template_levels(raw_dir: Path, cache_dir: Path) -> list[str]:
    ds = load_dataset("bgl", cache_dir=cache_dir, auto_build=False)
    tids = ds.template_ids
    counts: list[Counter] = [Counter() for _ in range(len(ds.templates))]
    with open(raw_dir / DATASET_SPECS["bgl"].raw_relpath, "r", encoding="latin-1") as f:
        for i, line in enumerate(f):
            if i >= len(tids):
                break
            parts = line.strip().split(None, 9)
            if len(parts) >= 9 and parts[8] in BGL_LEVELS:
                counts[int(tids[i])][parts[8]] += 1
    return [c.most_common(1)[0][0] if c else "NONE" for c in counts]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    a = ap.parse_args()
    for s, spec in DATASET_SPECS.items():
        build_cache(s, raw_dir=a.raw_dir, cache_dir=a.cache_dir, preserve_zero=True, keep_structured_level=False)
        ds = load_dataset(s, cache_dir=a.cache_dir, auto_build=False)
        n_lines, n_anom = len(ds.line_labels), int(ds.line_labels.sum())
        if (n_lines, n_anom) != (spec.expected_lines, spec.expected_anomalous_lines):
            raise SystemExit(f"{s}: got {n_lines} lines / {n_anom} anomalous, expected "
                             f"{spec.expected_lines} / {spec.expected_anomalous_lines}; check the raw file")
        levels = bgl_template_levels(a.raw_dir, a.cache_dir) if s == "bgl" else ["NONE"] * len(ds.templates)
        (a.cache_dir / s / "template_levels.json").write_text(json.dumps(levels))
        print(f"{s:12s} lines={n_lines:,} anomalous={n_anom:,} templates={len(ds.templates):,}", flush=True)


if __name__ == "__main__":
    main()
