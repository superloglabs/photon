"""Header stripping and exact LogLLM regex masking (reference + C fast path)."""

from __future__ import annotations

import ctypes
import os
import re
import subprocess
from pathlib import Path
from typing import Literal

import numpy as np

SystemType = Literal["bgl", "liberty", "spirit", "thunderbird"]

# Exact masking patterns from LogLLM (customDataset.py)
LOGLLM_PATTERNS: tuple[str, ...] = (
    r"True",
    r"true",
    r"False",
    r"false",
    r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion)\b",
    r"\b(Mon|Monday|Tue|Tuesday|Wed|Wednesday|Thu|Thursday|Fri|Friday|Sat|Saturday|Sun|Sunday)\b",
    r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+(\d{1,2})\s+\b",
    r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(:\d{1,5})?",  # IP
    r"([0-9A-Fa-f]{2}:){11}[0-9A-Fa-f]{2}",  # Special MAC
    r"([0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}",  # MAC
    r"[a-zA-Z0-9]*[:\.]*([/\\]+[^/\\\s\[\]]+)+[/\\]*",  # File Path
    r"\b[0-9a-fA-F]{8}\b",
    r"\b[0-9a-fA-F]{10}\b",
    r"(\w+[\w\.]*)@(\w+[\w\.]*)\-(\w+[\w\.]*)",
    r"(\w+[\w\.]*)@(\w+[\w\.]*)",
    r"[a-zA-Z\.\:\-\_]*\d[a-zA-Z0-9\.\:\-\_]*",  # word containing digit
)

_DOTS_RE = re.compile(r"[\.]{3,}")
_COMBINED_RE = re.compile("|".join(LOGLLM_PATTERNS))

# Number of leading header tokens before <Content>:
# LogLLM stripped mode:
#   BGL: <Label> <Id> <Date> <Code1> <Time> <Code2> <Component1> <Component2> <Level> <Content> -> 9
#   Liberty/Spirit/Thunderbird: <Label> <Id> <Date> <Admin> <Month> <Day> <Time> <AdminAddr> <Content> -> 8
# Production-realistic structured mode (strips ONLY label, timestamps, and node/host IDs; keeps Component & Level!):
#   BGL: strips first 6 (<Label> <Id> <Date> <Code1> <Time> <Code2>), keeps <Component1> <Component2> <Level> <Content>
#   Liberty/Spirit/Thunderbird: strips first 8, keeps daemon/process + content
HEADER_FIELDS: dict[str, int] = {
    "bgl": 9,
    "liberty": 8,
    "spirit": 8,
    "thunderbird": 8,
}

STRUCTURED_HEADER_FIELDS: dict[str, int] = {
    "bgl": 6,
    "liberty": 8,
    "spirit": 8,
    "thunderbird": 8,
}


def strip_header(raw_line: str, system: str) -> tuple[int, str]:
    """Strip leading header fields and return (is_anomalous, content).

    Uses fast whitespace splitting matching LogLLM's log_format fields.
    Line label is anomalous (1) iff the first token != '-'.
    """
    n_headers = HEADER_FIELDS[system.lower()]
    line = raw_line.strip()
    if not line:
        return 0, ""
    parts = line.split(None, n_headers)
    is_anom = 0 if parts[0] == "-" else 1
    content = parts[n_headers] if len(parts) > n_headers else ""
    return is_anom, content


def mask_message_ref(text: str) -> str:
    """Reference LogLLM regex masking (exact Python re implementation)."""
    if not text:
        return ""
    text = _DOTS_RE.sub(".. ", text)
    return _COMBINED_RE.sub("<*>", text)


def parse_and_mask_ref(raw_line: str, system: str) -> tuple[int, str]:
    """Reference end-to-end raw line -> (label, masked_message)."""
    label, content = strip_header(raw_line, system)
    return label, mask_message_ref(content)


# Compiled C fast masker (built on demand)
_C_LIB: ctypes.CDLL | None = None
# Single source of truth: the runtime's C masker.
_C_SRC = Path(__file__).resolve().parents[2] / "photon_runtime" / "_fastmask.c"
_C_SO = Path(__file__).with_name("_fastmask_repro.so")


def build_c_masker(force: bool = False) -> Path:
    """Compile photon_runtime/_fastmask.c into a shared library with $CC (default cc) -O3."""
    if _C_SO.exists() and not force:
        if _C_SO.stat().st_mtime >= _C_SRC.stat().st_mtime:
            return _C_SO
    cmd = [
        os.environ.get("CC", "cc"),
        "-O3",
        "-shared",
        "-fPIC",
        "-Wall",
        "-Wextra",
        str(_C_SRC),
        "-o",
        str(_C_SO),
    ]
    subprocess.run(cmd, check=True)
    return _C_SO


def get_c_lib() -> ctypes.CDLL | None:
    """Load compiled C fast masker if source exists."""
    global _C_LIB
    if _C_LIB is not None:
        return _C_LIB
    if not _C_SRC.exists():
        return None
    so_path = build_c_masker()
    lib = ctypes.CDLL(str(so_path))
    lib.mask_logllm_batch.argtypes = [
        ctypes.c_char_p,  # input bytes (newline separated)
        ctypes.c_size_t,  # input len
        ctypes.c_int,     # n_headers (8 or 9, or 0 for content-only)
        ctypes.c_char_p,  # out buffer
        ctypes.c_size_t,  # out cap
        ctypes.POINTER(ctypes.c_uint8),   # labels out
        ctypes.POINTER(ctypes.c_uint64),  # hashes out (FNV-1a 64)
        ctypes.POINTER(ctypes.c_uint32),  # offsets out (len n_lines + 1)
        ctypes.c_size_t,  # max_lines
    ]
    lib.mask_logllm_batch.restype = ctypes.c_ssize_t
    lib.mask_logllm_batch_ex.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,     # preserve_zero
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
    ]
    lib.mask_logllm_batch_ex.restype = ctypes.c_ssize_t
    _C_LIB = lib
    return _C_LIB


class FastMasker:
    """Reusable single-core C fast masker with zero per-window allocations."""

    def __init__(self, max_lines: int = 1024, out_cap: int = 512 * 1024) -> None:
        self._lib = get_c_lib()
        if self._lib is None:
            raise RuntimeError("C fast masker source _fastmask.c not found")
        self._max_lines = max_lines
        self._out_cap = out_cap
        self._out_buf = ctypes.create_string_buffer(out_cap)
        self._labels = np.empty(max_lines, dtype=np.uint8)
        self._hashes = np.empty(max_lines, dtype=np.uint64)
        self._offsets = np.empty(max_lines + 1, dtype=np.uint32)

    def _ensure_capacity(self, n_lines: int, est_bytes: int) -> None:
        if n_lines > self._max_lines:
            self._max_lines = max(n_lines, self._max_lines * 2)
            self._labels = np.empty(self._max_lines, dtype=np.uint8)
            self._hashes = np.empty(self._max_lines, dtype=np.uint64)
            self._offsets = np.empty(self._max_lines + 1, dtype=np.uint32)
        need_bytes = max(est_bytes * 3 + 4096, 65536)
        if need_bytes > self._out_cap:
            self._out_cap = need_bytes
            self._out_buf = ctypes.create_string_buffer(self._out_cap)

    def mask_batch_bytes(
        self,
        raw_block: bytes,
        system: str | None = None,
        n_lines_hint: int = 100,
        preserve_zero: bool = False,
        keep_structured_level: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bytes, int]:
        """Mask a newline-delimited raw bytes block in C.

        Returns (labels_arr, hashes_arr, offsets_arr, masked_bytes, n_lines).
        Caller can decode only cache-miss slices `masked_bytes[offsets[i]:offsets[i+1]]`,
        avoiding Python string allocation altogether on steady-state cache hits!
        """
        hdr_map = STRUCTURED_HEADER_FIELDS if keep_structured_level else HEADER_FIELDS
        n_headers = hdr_map[system.lower()] if system is not None else 0
        self._ensure_capacity(n_lines_hint, len(raw_block))
        while True:
            rc = self._lib.mask_logllm_batch_ex(
                raw_block,
                len(raw_block),
                n_headers,
                1 if preserve_zero else 0,
                self._out_buf,
                self._out_cap,
                self._labels.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                self._hashes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                self._offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                self._max_lines,
            )
            if rc >= 0:
                total_out = int(self._offsets[rc])
                return (
                    self._labels[:rc],
                    self._hashes[:rc],
                    self._offsets[: rc + 1],
                    self._out_buf.raw[:total_out],
                    int(rc),
                )
            if rc == -1:
                self._out_cap *= 2
                self._out_buf = ctypes.create_string_buffer(self._out_cap)
            else:
                raise ValueError(f"C masker fallback needed (rc={rc})")

    def parse_and_mask_lines(
        self, raw_lines: list[str], system: str
    ) -> tuple[list[int], list[int], list[str]]:
        """Convenience wrapper returning (labels, hashes, masked_strings)."""
        if not raw_lines:
            return [], [], []
        raw_block = ("\n".join(line.rstrip("\r\n") for line in raw_lines) + "\n").encode("latin-1")
        try:
            labels, hashes, offsets, out_bytes, n = self.mask_batch_bytes(
                raw_block, system=system, n_lines_hint=len(raw_lines) + 8
            )
            if n != len(raw_lines):
                raise ValueError("Line count mismatch")
            msgs = [
                out_bytes[offsets[i] : offsets[i + 1]].decode("latin-1")
                for i in range(n)
            ]
            return [int(labels[i]) for i in range(n)], [int(hashes[i]) for i in range(n)], msgs
        except ValueError:
            out_labels, out_hashes, out_msgs = [], [], []
            for line in raw_lines:
                lbl, msg = parse_and_mask_ref(line, system)
                out_labels.append(lbl)
                out_msgs.append(msg)
                # FNV-1a 64-bit
                h = 14695981039346656037
                for b in msg.encode("latin-1"):
                    h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
                out_hashes.append(h)
            return out_labels, out_hashes, out_msgs

