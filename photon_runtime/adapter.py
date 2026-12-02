"""Online adapter: streaming port of the paper's PhotonChampionV4 (same arithmetic, growable template store).

Per template id (tid, assigned in first-seen order) it keeps the cold-path outputs. Per window it scores
unjudged templates with: base logit + hybrid Ridge (target verdicts + fading source fault anchors)
+ nearest-verdict similarity terms + window repetition terms, and compares against an
FDR-controlled threshold.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class WindowDecision:
    is_anomalous: bool
    score: float
    suspect_tids: list[int] = field(default_factory=list)


class _Grow:
    def __init__(self, dim: int | None, dtype=np.float32) -> None:
        self.n = 0
        shape = (64,) if dim is None else (64, dim)
        self.a = np.zeros(shape, dtype=dtype)

    def extend(self, x: np.ndarray) -> None:
        m = len(x)
        if self.n + m > len(self.a):
            cap = max(2 * len(self.a), self.n + m)
            b = np.zeros((cap,) + self.a.shape[1:], dtype=self.a.dtype)
            b[: self.n] = self.a[: self.n]
            self.a = b
        self.a[self.n : self.n + m] = x
        self.n += m


class OnlineAdapter:
    def __init__(self, cfg: dict, anchor_hybrid: np.ndarray | None) -> None:
        self.cfg = cfg
        self._anchors = anchor_hybrid.astype(np.float32) if anchor_hybrid is not None else None
        self._base = _Grow(None)
        self._dense: _Grow | None = None
        self._hyb: _Grow | None = None
        self.reset()

    # ----- template store -----
    @property
    def n_templates(self) -> int:
        return self._base.n

    def add_templates(self, dense: np.ndarray, hybrid: np.ndarray, z_sev34, z_yesno, z_src) -> None:
        c = self.cfg
        base = (c["w_sev34"] * z_sev34 + c["w_yesno"] * z_yesno + c["w_src"] * z_src).astype(np.float32)
        if self._dense is None:
            self._dense = _Grow(dense.shape[1])
            self._hyb = _Grow(hybrid.shape[1])
        self._base.extend(base)
        self._dense.extend(dense.astype(np.float32))
        self._hyb.extend(hybrid.astype(np.float32))

    def reset(self) -> None:
        """Forget all verdicts and adaptive state (keeps cached template outputs)."""
        self.verdicts: dict[int, int] = {}
        self._fault_dense: list[np.ndarray] = []
        self._benign_dense: list[np.ndarray] = []
        self._fault_hyb: list[np.ndarray] = []
        self._benign_hyb: list[np.ndarray] = []
        self._fault_dense_mat = None
        self._benign_dense_mat = None
        self._ridge_w = None
        self._ridge_center = None
        self.threshold = float(self.cfg["base_threshold"])
        self._ewma_alerts = 0.0
        self._ewma_fps = 0.0
        self._consec_fps = 0
        self._version = 0
        self._static_cache: dict[int, tuple[int, float]] = {}
        self._ewma_nu: float | None = None
        self._last_nu = 1

    # ----- scoring -----
    def _refit_ridge(self) -> None:
        c = self.cfg
        n_pos, n_neg = len(self._fault_hyb), len(self._benign_hyb)
        if c["ridge_weight"] <= 0.0 or n_neg < c["ridge_min_neg"]:
            self._ridge_w = self._ridge_center = None
            return
        pos_blocks, pos_weights = [], []
        if n_pos > 0:
            pos_blocks.append(np.vstack(self._fault_hyb).astype(np.float64))
            pos_weights.append(np.ones(n_pos, dtype=np.float64))
        if self._anchors is not None and c["source_anchor_weight"] > 0.0:
            fade = c["source_anchor_weight"] / (1.0 + 0.5 * n_pos)
            n_anc = len(self._anchors)
            pos_blocks.append(self._anchors.astype(np.float64))
            pos_weights.append(np.full(n_anc, fade * max(n_pos, 2) / n_anc, dtype=np.float64))
        if not pos_blocks:
            self._ridge_w = self._ridge_center = None
            return
        X_pos = np.vstack(pos_blocks)
        w_pos_raw = np.concatenate(pos_weights)
        X_neg = np.vstack(self._benign_hyb).astype(np.float64)
        w_neg_raw = np.ones(n_neg, dtype=np.float64)
        tot_n = float(len(X_pos) + len(X_neg))
        w_pos = w_pos_raw * (0.5 * tot_n / max(w_pos_raw.sum(), 1e-8))
        w_neg = w_neg_raw * (0.5 * tot_n / max(w_neg_raw.sum(), 1e-8))
        pos_mean = (X_pos * w_pos[:, None]).sum(axis=0) / w_pos.sum()
        neg_mean = (X_neg * w_neg[:, None]).sum(axis=0) / w_neg.sum()
        center = 0.5 * (pos_mean + neg_mean)
        X = np.vstack([X_pos, X_neg]) - center
        y = np.concatenate([np.ones(len(X_pos)), -np.ones(len(X_neg))])
        sq = np.sqrt(np.concatenate([w_pos, w_neg]))
        Xw = X * sq[:, None]
        yw = y * sq
        K = Xw @ Xw.T
        K[np.diag_indices_from(K)] += c["ridge_lambda"]
        alpha = np.linalg.solve(K, yw)
        self._ridge_w = (Xw.T @ alpha).astype(np.float32)
        self._ridge_center = center.astype(np.float32)

    def static_logit(self, tid: int) -> float:
        cached = self._static_cache.get(tid)
        if cached is not None and cached[0] == self._version:
            return cached[1]
        c = self.cfg
        z = float(self._base.a[tid])
        if self._ridge_w is not None:
            delta = float(np.dot(self._ridge_w, self._hyb.a[tid] - self._ridge_center))
            z += c["ridge_weight"] * float(np.clip(delta, -1.5, 1.5))
        e = self._dense.a[tid]
        if self._fault_dense_mat is not None and c["pos_proto_alpha"] > 0.0:
            cp = float((self._fault_dense_mat @ e).max())
            fl = c["pos_proto_sim_floor"]
            if cp > fl:
                z += c["pos_proto_alpha"] * (cp - fl) / (1.0 - fl + 1e-6)
        if self._benign_dense_mat is not None and c["neg_proto_alpha"] > 0.0:
            cn = float((self._benign_dense_mat @ e).max())
            fl = c["neg_proto_sim_floor"]
            if cn > fl:
                z -= c["neg_proto_alpha"] * (cn - fl) / (1.0 - fl + 1e-6)
        self._static_cache[tid] = (self._version, z)
        return z

    def predict(self, counts: dict[int, int]) -> WindowDecision:
        """counts: {tid: number of lines in this window}."""
        c = self.cfg
        tids = sorted(counts)
        nu = len(tids)
        self._last_nu = nu
        v = self.verdicts
        for tid in tids:
            if v.get(tid) == 1:
                return WindowDecision(True, 1.0, [tid])
        b_div = 0.0
        if c["w_div"] > 0.0 and self._ewma_nu is not None:
            rel_nu = nu / (self._ewma_nu + 1.0)
            b_div = c["w_div"] * float(np.clip(-math.log(rel_nu + 0.15), -1.5, 2.0))
        best = 0.0
        cands: list[tuple[float, int]] = []
        w_burst, thr, z_gate = c["w_burst"], self.threshold, c["behavioral_z_gate"]
        for tid in tids:
            if v.get(tid) == 0:
                continue
            zs = self.static_logit(tid)
            z = zs
            if zs >= z_gate:
                z += b_div
                if w_burst > 0.0:
                    cnt = counts[tid]
                    if cnt >= 2:
                        bc = math.log1p(cnt) - 1.0
                        if bc > 0.0:
                            z += w_burst * bc
            p = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))
            if p > best:
                best = p
            if p >= thr:
                cands.append((p, tid))
        if cands:
            cands.sort(reverse=True)
            return WindowDecision(True, cands[0][0], [t for _, t in cands[: c["max_suspects_per_alert"]]])
        return WindowDecision(False, best, [])

    # ----- learning -----
    def update_from_verdicts(self, window_tids, new_verdicts: dict[int, int]) -> None:
        """Call after every alerted window (new_verdicts may be empty)."""
        c = self.cfg
        had_confirmed = any(self.verdicts.get(int(t)) == 1 for t in window_tids)
        if new_verdicts:
            for tid, val in new_verdicts.items():
                self.verdicts[tid] = val
                if val == 1:
                    self._fault_dense.append(self._dense.a[tid].copy())
                    self._fault_hyb.append(self._hyb.a[tid].copy())
                else:
                    self._benign_dense.append(self._dense.a[tid].copy())
                    self._benign_hyb.append(self._hyb.a[tid].copy())
            self._version += 1
            self._fault_dense_mat = np.vstack(self._fault_dense) if self._fault_dense else None
            self._benign_dense_mat = np.vstack(self._benign_dense) if self._benign_dense else None
            self._refit_ridge()
        is_fp = (not had_confirmed) and bool(new_verdicts) and all(x == 0 for x in new_verdicts.values())
        d = c["fdr_ewma_decay"]
        self._ewma_alerts = d * self._ewma_alerts + 1.0
        self._ewma_fps = d * self._ewma_fps + (1.0 if is_fp else 0.0)
        est = self._ewma_fps / (self._ewma_alerts + c["fdr_prior_n"])
        if is_fp:
            self._consec_fps += 1
            if est > c["target_fdr"] or self._consec_fps >= 4:
                self.threshold = min(c["max_threshold"], self.threshold + c["fdr_step_up"])
        else:
            self._consec_fps = 0
            if est < c["target_fdr"] * 0.6:
                self.threshold = max(c["base_threshold"], self.threshold - c["fdr_step_down"])

    def observe_normal(self) -> None:
        """Call after every window predicted normal."""
        c = self.cfg
        if self._ewma_nu is None:
            self._ewma_nu = float(self._last_nu)
        else:
            d = c["ewma_nu_decay"]
            self._ewma_nu = d * self._ewma_nu + (1.0 - d) * float(self._last_nu)
        if self.threshold > c["base_threshold"]:
            self.threshold = max(c["base_threshold"], self.threshold - c["normal_relax_rate"])
