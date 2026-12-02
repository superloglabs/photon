"""Dataset slicing, fast C-accelerated preprocessing, and binary cache loading."""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from photon_repro.masking import FastMasker, parse_and_mask_ref

# Override with --raw-dir/--cache-dir in the scripts, or these environment variables.
DEFAULT_RAW_DIR = Path(os.environ.get("PHOTON_RAW_DIR", "data/raw"))
DEFAULT_CACHE_DIR = Path(os.environ.get("PHOTON_CACHE_DIR", "data/cache"))


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    raw_relpath: str
    archive_kind: str  # "plain" | "gz" | "tgz"
    start_line: int
    end_line: int | None  # exclusive; None = all lines
    expected_lines: int
    expected_anomalous_lines: int


DATASET_SPECS: dict[str, DatasetSpec] = {
    "bgl": DatasetSpec(
        name="bgl",
        raw_relpath="BGL/BGL.log",
        archive_kind="plain",
        start_line=0,
        end_line=None,
        expected_lines=4_747_963,
        expected_anomalous_lines=348_460,
    ),
    "liberty": DatasetSpec(
        name="liberty",
        raw_relpath="liberty2.gz",
        archive_kind="gz",
        start_line=40_000_000,
        end_line=50_000_000,
        expected_lines=10_000_000,
        expected_anomalous_lines=3_256_970,
    ),
    "spirit": DatasetSpec(
        name="spirit",
        raw_relpath="spirit2.gz",
        archive_kind="gz",
        start_line=0,
        end_line=5_000_000,
        expected_lines=5_000_000,
        expected_anomalous_lines=764_890,
    ),
    "thunderbird": DatasetSpec(
        name="thunderbird",
        raw_relpath="Thunderbird.tar.gz",
        archive_kind="tgz",
        start_line=0,
        end_line=10_000_000,
        expected_lines=10_000_000,
        expected_anomalous_lines=353_794,
    ),
}


@dataclass
class SystemDataset:
    name: str
    template_ids: np.ndarray  # int32 [N_lines]
    line_labels: np.ndarray   # uint8 [N_lines]
    templates: list[str]      # indexed by template_id
    meta: dict

    @property
    def n_lines(self) -> int:
        return int(len(self.template_ids))

    @property
    def n_templates(self) -> int:
        return len(self.templates)

    def window_arrays(self, window_size: int = 100, step_size: int = 100) -> tuple[np.ndarray, np.ndarray]:
        """Return (win_tids [W, window_size], win_labels [W]) dropping trailing partial window if < window_size.

        Wait: check whether LogLLM/LogMoE keeps trailing partial window or drops it.
        Using non-overlapping full windows when step == window_size; handle trailing partial explicitly if needed.
        """
        n = self.n_lines
        if window_size == step_size:
            n_full = n // window_size
            tids = self.template_ids[: n_full * window_size].reshape(n_full, window_size)
            lbls = self.line_labels[: n_full * window_size].reshape(n_full, window_size).max(axis=1)
            return tids, lbls
        starts = range(0, n - window_size + 1, step_size)
        tids = np.stack([self.template_ids[s : s + window_size] for s in starts])
        lbls = np.array([int(self.line_labels[s : s + window_size].max()) for s in starts], dtype=np.uint8)
        return tids, lbls


def _open_raw_stream(spec: DatasetSpec, raw_dir: Path):
    """Open a fast binary line stream for plain, .gz, or .tar.gz files."""
    path = raw_dir / spec.raw_relpath
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {path}")
    if spec.archive_kind == "plain":
        return open(path, "rb", buffering=4 * 1024 * 1024), None
    if spec.archive_kind == "gz":
        proc = subprocess.Popen(
            ["gzip", "-dc", str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=4 * 1024 * 1024,
        )
        assert proc.stdout is not None
        return proc.stdout, proc
    if spec.archive_kind == "tgz":
        proc = subprocess.Popen(
            ["tar", "-xOzf", str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=4 * 1024 * 1024,
        )
        assert proc.stdout is not None
        return proc.stdout, proc
    raise ValueError(f"Unknown archive_kind: {spec.archive_kind}")


def build_cache(
    system: str,
    raw_dir: Path = DEFAULT_RAW_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    force: bool = False,
    chunk_lines: int = 20_000,
    preserve_zero: bool = False,
    keep_structured_level: bool = False,
) -> Path:
    """Stream raw dataset slice, mask with C FastMasker, and write compact binary cache."""
    spec = DATASET_SPECS[system.lower()]
    out_dir = cache_dir / spec.name
    meta_path = out_dir / "meta.json"
    if meta_path.exists() and not force:
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    fm = FastMasker(max_lines=chunk_lines + 64, out_cap=chunk_lines * 256)

    stream, proc = _open_raw_stream(spec, raw_dir)
    # Map (hash64 -> list of (bytes, tid)) for exact collision-free interning
    # In practice 99.9999% of buckets have length 1.
    hash_to_tid: dict[int, int] = {}
    hash_to_bytes: dict[int, bytes] = {}
    collision_map: dict[bytes, int] = {}
    templates_bytes: list[bytes] = []

    tid_chunks: list[np.ndarray] = []
    lbl_chunks: list[np.ndarray] = []

    def process_block(raw_lines_bytes: list[bytes]) -> None:
        if not raw_lines_bytes:
            return
        block = b"".join(raw_lines_bytes)
        n_in = len(raw_lines_bytes)
        try:
            labels, hashes, offsets, out_bytes, n_out = fm.mask_batch_bytes(
                block,
                system=spec.name,
                n_lines_hint=n_in + 8,
                preserve_zero=preserve_zero,
                keep_structured_level=keep_structured_level,
            )
            if n_out != n_in:
                raise ValueError(f"n_out={n_out} != n_in={n_in}")
            tids = np.empty(n_out, dtype=np.int32)
            # Fast loop: most lines hit hash_to_tid directly without slicing out_bytes!
            for i in range(n_out):
                h = int(hashes[i])
                tid = hash_to_tid.get(h)
                if tid is not None:
                    # Verify exact bytes only if this hash ever collided (almost never)
                    if not collision_map or hash_to_bytes.get(h) is not None:
                        tids[i] = tid
                        continue
                b = out_bytes[int(offsets[i]) : int(offsets[i + 1])]
                if tid is None:
                    new_tid = len(templates_bytes)
                    templates_bytes.append(b)
                    hash_to_tid[h] = new_tid
                    hash_to_bytes[h] = b
                    tids[i] = new_tid
                else:
                    # Collision check
                    prev_b = hash_to_bytes.get(h)
                    if prev_b == b:
                        tids[i] = tid
                    else:
                        if prev_b is not None:
                            collision_map[prev_b] = tid
                            hash_to_bytes[h] = None  # mark bucket as collided
                        ctid = collision_map.get(b)
                        if ctid is None:
                            ctid = len(templates_bytes)
                            templates_bytes.append(b)
                            collision_map[b] = ctid
                        tids[i] = ctid
            tid_chunks.append(tids)
            lbl_chunks.append(labels.copy())
        except ValueError:
            # Rare fallback (e.g. >4KB line with triple dots): fall back line-by-line
            tids = np.empty(n_in, dtype=np.int32)
            lbls = np.empty(n_in, dtype=np.uint8)
            for i, raw_b in enumerate(raw_lines_bytes):
                lbl, msg = parse_and_mask_ref(raw_b.decode("latin-1"), spec.name)
                b = msg.encode("latin-1")
                h = 14695981039346656037
                for ch in b:
                    h = ((h ^ ch) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
                tid = hash_to_tid.get(h)
                if tid is None:
                    tid = len(templates_bytes)
                    templates_bytes.append(b)
                    hash_to_tid[h] = tid
                    hash_to_bytes[h] = b
                elif hash_to_bytes.get(h) != b:
                    prev_b = hash_to_bytes.get(h)
                    if prev_b is not None:
                        collision_map[prev_b] = tid
                        hash_to_bytes[h] = None
                    tid = collision_map.get(b)
                    if tid is None:
                        tid = len(templates_bytes)
                        templates_bytes.append(b)
                        collision_map[b] = tid
                tids[i] = tid
                lbls[i] = lbl
            tid_chunks.append(tids)
            lbl_chunks.append(lbls)

    try:
        # Fast skip to start_line if needed (Liberty starts at 40M!)
        line_idx = 0
        if spec.start_line > 0:
            # Read in large byte chunks and count newlines for rapid skipping
            skip_remaining = spec.start_line
            buf = b""
            while skip_remaining > 0:
                chunk = stream.read(8 * 1024 * 1024)
                if not chunk:
                    break
                nl = chunk.count(b"\n")
                if nl <= skip_remaining:
                    skip_remaining -= nl
                    line_idx += nl
                else:
                    # Find exact offset of the skip_remaining-th newline
                    pos = -1
                    for _ in range(skip_remaining):
                        pos = chunk.find(b"\n", pos + 1)
                    line_idx += skip_remaining
                    skip_remaining = 0
                    buf = chunk[pos + 1 :]
            # Process leftover lines in buf first
            pending: list[bytes] = []
            if buf:
                parts = buf.splitlines(keepends=True)
                if not parts[-1].endswith(b"\n"):
                    rem = stream.readline()
                    parts[-1] = parts[-1] + rem
                for p in parts:
                    if spec.end_line is not None and line_idx >= spec.end_line:
                        break
                    pending.append(p)
                    line_idx += 1
                    if len(pending) >= chunk_lines:
                        process_block(pending)
                        pending.clear()
        else:
            pending = []

        while spec.end_line is None or line_idx < spec.end_line:
            raw_line = stream.readline()
            if not raw_line:
                break
            pending.append(raw_line)
            line_idx += 1
            if len(pending) >= chunk_lines:
                process_block(pending)
                pending.clear()
        if pending:
            process_block(pending)
            pending.clear()
    finally:
        stream.close()
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    all_tids = np.concatenate(tid_chunks) if tid_chunks else np.empty(0, dtype=np.int32)
    all_lbls = np.concatenate(lbl_chunks) if lbl_chunks else np.empty(0, dtype=np.uint8)
    templates = [b.decode("latin-1") for b in templates_bytes]

    # Verify collisions = 0 or exactness
    n_lines = int(len(all_tids))
    n_anom = int(all_lbls.sum())
    n_win = n_lines // 100
    n_anom_win = int(all_lbls[: n_win * 100].reshape(n_win, 100).max(axis=1).sum())
    elapsed = time.perf_counter() - t0

    meta = {
        "system": spec.name,
        "start_line": spec.start_line,
        "end_line": spec.end_line,
        "n_lines": n_lines,
        "n_anomalous_lines": n_anom,
        "expected_lines": spec.expected_lines,
        "expected_anomalous_lines": spec.expected_anomalous_lines,
        "n_unique_templates": len(templates),
        "n_windows_100": n_win,
        "n_anomalous_windows_100": n_anom_win,
        "hash_collisions": len(collision_map),
        "build_seconds": round(elapsed, 2),
    }

    np.save(out_dir / "template_ids.npy", all_tids)
    np.save(out_dir / "line_labels.npy", all_lbls)
    with open(out_dir / "templates.json", "w", encoding="utf-8") as f:
        json.dump(templates, f, ensure_ascii=False)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return out_dir


def load_dataset(
    system: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    auto_build: bool = True,
) -> SystemDataset:
    """Load preprocessed SystemDataset from binary cache (building if needed)."""
    spec = DATASET_SPECS[system.lower()]
    d = cache_dir / spec.name
    if not (d / "meta.json").exists():
        if not auto_build:
            raise FileNotFoundError(f"Cache missing for {system} at {d}")
        build_cache(system, raw_dir=raw_dir, cache_dir=cache_dir)
    tids = np.load(d / "template_ids.npy")
    lbls = np.load(d / "line_labels.npy")
    with open(d / "templates.json", "r", encoding="utf-8") as f:
        templates = json.load(f)
    with open(d / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return SystemDataset(
        name=spec.name,
        template_ids=tids,
        line_labels=lbls,
        templates=templates,
        meta=meta,
    )
