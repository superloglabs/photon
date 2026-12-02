"""Streaming detector: raw log lines in -> per-window alerts + suspect templates out."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .adapter import OnlineAdapter
from .masker import Masker
from .model import PhotonModel


@dataclass
class Suspect:
    template_id: int
    template: str
    needs_verdict: bool  # False if this template was already judged (cached verdict)


@dataclass
class WindowResult:
    index: int
    is_alert: bool
    score: float
    suspects: list[Suspect]
    n_lines: int
    n_new_templates: int


@dataclass
class Stats:
    windows: int = 0
    lines: int = 0
    alerts: int = 0
    verdicts_requested: int = 0
    templates: int = 0
    cold_seconds: float = 0.0
    total_seconds: float = 0.0
    window_ms: list[float] = field(default_factory=list)


class PhotonDetector:
    """Online Photon detector.

    Usage, one window at a time:
        res = det.process_window(lines)            # lines: list[str], typically 100
        if res.is_alert:
            det.feedback({s.template_id: investigator(s.template) for s in res.suspects if s.needs_verdict})

    `feedback` is optional; if the next window arrives first, the alert is recorded with no verdict.
    Verdicts: 1/True = fault, 0/False = benign.
    """

    def __init__(
        self,
        model: PhotonModel,
        window_size: int = 100,
        header_fields: int = 0,
        adapter_overrides: dict | None = None,
        record_window_latency: bool = False,
    ) -> None:
        self.model = model
        self.window_size = window_size
        pp = model.config["preprocessing"]
        self.masker = Masker(preserve_zero=pp["preserve_zero"], max_chars=pp["max_chars"], header_fields=header_fields)
        cfg = model.adapter_config
        cfg.update(adapter_overrides or {})
        self.adapter = OnlineAdapter(cfg, model.anchor_hybrid)
        self.templates: list[str] = []
        self._tid: dict[int, int] = {}
        self._pending: tuple[list[int], set[int]] | None = None
        self._idx = 0
        self.stats = Stats()
        self._record = record_window_latency

    @classmethod
    def from_pretrained(
        cls, model: str | Path, num_threads: int | None = 1, revision: str | None = None, **kw
    ) -> "PhotonDetector":
        """model: local directory or Hugging Face repo id ("superloglabs/photon-1.0")."""
        return cls(PhotonModel(model, num_threads=num_threads, revision=revision), **kw)

    # ----- internals -----
    def _settle(self, verdicts: dict[int, int] | None) -> None:
        if self._pending is None:
            return
        window_tids, suspects = self._pending
        new = {}
        for tid, v in (verdicts or {}).items():
            tid = int(tid)
            if v is None or tid in self.adapter.verdicts:
                continue
            if tid not in suspects:
                raise ValueError(f"template {tid} was not a suspect of the last alert")
            new[tid] = int(bool(v))
        self.adapter.update_from_verdicts(window_tids, new)
        self._pending = None

    def _add_templates(self, texts: list[str]) -> None:
        t0 = time.perf_counter()
        co = self.model.cold_outputs(texts)
        self.adapter.add_templates(co.dense, co.hybrid, co.z_sev34, co.z_yesno, co.z_src)
        self.stats.cold_seconds += time.perf_counter() - t0

    # ----- public API -----
    def process_window(self, lines: list[str]) -> WindowResult:
        t0 = time.perf_counter()
        self._settle(None)
        hashes, off, out = self.masker.mask_batch(lines)
        hl = hashes.tolist()
        tid_of = self._tid
        new: dict[int, int] = {}
        for i, h in enumerate(hl):
            if h not in tid_of and h not in new:
                new[h] = i
        if new:
            texts = []
            for h, i in new.items():
                tid_of[h] = len(self.templates)
                t = out[off[i] : off[i + 1]].decode("utf-8", "replace")
                self.templates.append(t)
                texts.append(t)
            self._add_templates(texts)
        counts: dict[int, int] = {}
        for h in hl:
            t = tid_of[h]
            counts[t] = counts.get(t, 0) + 1

        dec = self.adapter.predict(counts)
        suspects = [Suspect(t, self.templates[t], t not in self.adapter.verdicts) for t in dec.suspect_tids]
        if dec.is_anomalous:
            self._pending = (list(counts), {s.template_id for s in suspects})
            self.stats.alerts += 1
            self.stats.verdicts_requested += sum(s.needs_verdict for s in suspects)
        else:
            self.adapter.observe_normal()
        res = WindowResult(self._idx, dec.is_anomalous, dec.score, suspects, len(lines), len(new))
        self._idx += 1
        st = self.stats
        st.windows += 1
        st.lines += len(lines)
        st.templates = len(self.templates)
        dt = time.perf_counter() - t0
        st.total_seconds += dt
        if self._record:
            st.window_ms.append(dt * 1000.0)
        return res

    def feedback(self, verdicts: dict[int, int | bool | None]) -> None:
        """Verdicts for the suspects of the most recent alert (template_id -> fault?)."""
        self._settle(verdicts)

    def run(
        self,
        lines: Iterable[str],
        investigator: Callable[[str], int | bool | None] | None = None,
        flush: bool = True,
    ) -> Iterator[WindowResult]:
        """Process a line stream in windows. `investigator(template) -> fault?` is called once per
        suspect template that has no cached verdict; return None to give no verdict."""
        buf: list[str] = []
        for ln in lines:
            buf.append(ln)
            if len(buf) == self.window_size:
                yield self._run_one(buf, investigator)
                buf = []
        if buf and flush:
            yield self._run_one(buf, investigator)
        self._settle(None)

    def _run_one(self, buf, investigator) -> WindowResult:
        res = self.process_window(buf)
        if res.is_alert:
            verdicts = {}
            if investigator is not None:
                for s in res.suspects:
                    if s.needs_verdict:
                        verdicts[s.template_id] = investigator(s.template)
            self.feedback(verdicts)
        return res

    def template_scores(self) -> np.ndarray:
        """Current static logit of every template seen so far (higher = more suspicious)."""
        return np.array([self.adapter.static_logit(t) for t in range(len(self.templates))], dtype=np.float32)
