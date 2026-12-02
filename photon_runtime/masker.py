"""C log masker (LogLLM regex set, literal zeros kept as <0>) with 64-bit FNV-1a template hashes."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

_SRC = Path(__file__).with_name("_fastmask.c")
_LIB = Path(__file__).with_name("_fastmask.dylib" if sys.platform == "darwin" else "_fastmask.so")


def build_masker(force: bool = False, cc: str | None = None) -> Path:
    """Compile _fastmask.c into a shared library next to this file (needs a C compiler)."""
    if _LIB.exists() and not force and _LIB.stat().st_mtime >= _SRC.stat().st_mtime:
        return _LIB
    cc = cc or os.environ.get("CC", "cc")
    subprocess.run([cc, "-O3", "-shared", "-fPIC", str(_SRC), "-o", str(_LIB)], check=True)
    return _LIB


def _load() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(build_masker()))
    lib.mask_logllm_batch_ex.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_int,  # n_headers
        ctypes.c_int,  # preserve_zero
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
    ]
    lib.mask_logllm_batch_ex.restype = ctypes.c_ssize_t
    return lib


def normalize_line(line: str, max_chars: int = 400) -> str:
    """Collapse all whitespace (including embedded newlines) to single spaces and truncate."""
    return " ".join(line.split())[:max_chars]


class Masker:
    """Masks a batch of log messages in one C call.

    header_fields: number of leading whitespace-separated fields to drop before masking
    (e.g. timestamp/host columns). 0 keeps the whole line.
    """

    def __init__(self, preserve_zero: bool = True, max_chars: int = 400, header_fields: int = 0) -> None:
        self._lib = _load()
        self.preserve_zero = preserve_zero
        self.max_chars = max_chars
        self.header_fields = header_fields
        self._cap_lines = 0
        self._out_cap = 1 << 16
        self._out = ctypes.create_string_buffer(self._out_cap)
        self._grow_lines(256)

    def _grow_lines(self, n: int) -> None:
        self._cap_lines = n
        self._labels = np.empty(n, dtype=np.uint8)
        self._hashes = np.empty(n, dtype=np.uint64)
        self._offsets = np.empty(n + 1, dtype=np.uint32)

    def _prepare(self, lines: list[str]) -> bytes:
        mc = self.max_chars
        prepped = []
        for ln in lines:
            # Cheap checks first; only normalize lines that need it.
            if len(ln) > mc or "  " in ln or "\t" in ln or "\n" in ln or "\r" in ln:
                ln = normalize_line(ln, mc)
            prepped.append(ln)
        # surrogatepass: never fail on lone surrogates (e.g. from JSON "\\ud800"); invalid bytes decode to U+FFFD.
        return ("\n".join(prepped) + "\n").encode("utf-8", "surrogatepass")

    def mask_batch(self, lines: list[str]) -> tuple[np.ndarray, np.ndarray, bytes]:
        """Returns (hashes[n] uint64, offsets[n+1], masked_bytes). Decode only what you need."""
        if not lines:
            return np.empty(0, np.uint64), np.zeros(1, np.uint32), b""
        block = self._prepare(lines)
        if len(lines) > self._cap_lines:
            self._grow_lines(max(len(lines), 2 * self._cap_lines))
        need = 3 * len(block) + 4096
        if need > self._out_cap:
            self._out_cap = need
            self._out = ctypes.create_string_buffer(need)
        while True:
            rc = self._lib.mask_logllm_batch_ex(
                block,
                len(block),
                self.header_fields,
                1 if self.preserve_zero else 0,
                self._out,
                self._out_cap,
                self._labels.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                self._hashes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                self._offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                self._cap_lines,
            )
            if rc >= 0:
                break
            if rc == -1:
                self._out_cap *= 2
                self._out = ctypes.create_string_buffer(self._out_cap)
            else:
                raise RuntimeError(f"masker error rc={rc}")
        if rc != len(lines):
            raise RuntimeError(f"masker returned {rc} lines for {len(lines)} inputs")
        end = int(self._offsets[rc])
        return self._hashes[:rc], self._offsets[: rc + 1], self._out.raw[:end]

    def mask(self, lines: list[str]) -> list[str]:
        """Convenience: return masked template strings."""
        _, off, out = self.mask_batch(lines)
        return [out[off[i] : off[i + 1]].decode("utf-8", "replace") for i in range(len(lines))]
