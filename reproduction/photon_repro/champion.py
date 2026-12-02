"""Photon v4 Champion: Dual-teacher 33M student + Hybrid Lexical-Semantic Source-Anchored Ridge
+ Causal Normal-Window Diversity Collapse & Asymmetric Burst Boost + Deadlock-Free FDR Guard."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from photon_repro.evaluator import WindowPrediction


def build_stateless_hybrid_features(
    templates: list[str],
    dense_embs: np.ndarray,
    w_emb: float = 0.65,
    w_word: float = 0.45,
    w_char: float = 0.35,
    w_pref: float = 0.55,
) -> np.ndarray:
    """Strictly stateless/causal hybrid representation (zero .fit() on target templates!).

    Combines L2-normalized dense embeddings with hashed word 1-2g, char_wb 3-5g,
    and leading-3-token daemon/level prefix features.
    """
    clean = [t if t else "(empty)" for t in templates]
    prefixes = [" ".join(t.split()[:3]) for t in clean]

    hv_word = HashingVectorizer(
        n_features=1024, ngram_range=(1, 2), norm="l2", alternate_sign=False
    )
    hv_char = HashingVectorizer(
        n_features=1024, analyzer="char_wb", ngram_range=(3, 5), norm="l2", alternate_sign=False
    )
    hv_pref = HashingVectorizer(
        n_features=512, ngram_range=(1, 2), norm="l2", alternate_sign=False
    )

    Xw = hv_word.transform(clean).toarray().astype(np.float32)
    Xc = hv_char.transform(clean).toarray().astype(np.float32)
    Xp = hv_pref.transform(prefixes).toarray().astype(np.float32)

    H = np.hstack([w_emb * dense_embs, w_word * Xw, w_char * Xc, w_pref * Xp]).astype(np.float32)
    return H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-8)


def calibrate_cosine_floors_on_sources(
    source_embs_list: list[np.ndarray],
    pos_quantile: float = 95.0,
    neg_quantile: float = 99.4,
    max_per_source: int = 400,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute source-only cosine similarity quantiles (zero target leakage!)."""
    rng = np.random.default_rng(seed)
    sims = []
    for E in source_embs_list:
        n = len(E)
        if n > max_per_source:
            idx = rng.choice(n, size=max_per_source, replace=False)
            Es = E[idx]
        else:
            Es = E
        S = Es @ Es.T
        tri = S[np.triu_indices(len(Es), k=1)]
        sims.append(tri)
    all_s = np.concatenate(sims)
    return float(np.percentile(all_s, pos_quantile)), float(np.percentile(all_s, neg_quantile))


@dataclass
class ChampionV4Config:
    # Offline dual-teacher + source score blend (weights sum to 1)
    w_sev34: float = 0.35
    w_yesno: float = 0.25
    w_src: float = 0.40
    # Decision threshold on adapted probability
    base_threshold: float = 0.94
    # Online source-anchored hybrid Ridge site-policy adapter
    ridge_weight: float = 3.5
    ridge_lambda: float = 2.0
    source_anchor_weight: float = 0.35
    ridge_min_neg: int = 3
    # Conservative local prototypes (using source-quantile calibrated floors on dense embs)
    pos_proto_alpha: float = 2.0
    pos_proto_sim_floor: float = 0.74
    neg_proto_alpha: float = 2.5
    neg_proto_sim_floor: float = 0.88
    # Causal behavioral signals (+3.3 us / 100 lines; from exp1):
    # - w_div: normal-window template diversity collapse (ewma_nu updated ONLY in observe_normal!)
    # - w_burst: asymmetric NON-NEGATIVE within-window line concentration boost (zero penalty for cnt=1!)
    # - behavioral_z_gate: ONLY apply burst/diversity boost when static semantic logit >= behavioral_z_gate
    #   (prevents 100-line floods of benign boot/status banners like "No topology change" from false-alarming!)
    w_div: float = 0.45
    w_burst: float = 0.65
    behavioral_z_gate: float = 0.0
    ewma_nu_decay: float = 0.99
    # Deadlock-free Laplace-smoothed FDR guard
    target_fdr: float = 0.06
    fdr_prior_n: float = 20.0
    fdr_step_up: float = 0.015
    fdr_step_down: float = 0.005
    normal_relax_rate: float = 0.001
    max_threshold: float = 0.985
    fdr_ewma_decay: float = 0.96
    max_suspects_per_alert: int = 1


class PhotonChampionV4:
    """Unified Photon v4 online causal detector."""

    def __init__(
        self,
        cfg: ChampionV4Config | None = None,
        source_fault_anchors_hyb: np.ndarray | None = None,
    ) -> None:
        self.cfg = cfg or ChampionV4Config()
        self._src_anchors = (
            source_fault_anchors_hyb.astype(np.float32)
            if source_fault_anchors_hyb is not None
            else None
        )
        self._dense_embs: np.ndarray | None = None
        self._hyb_embs: np.ndarray | None = None
        self._base_logits: np.ndarray | None = None

        self._verdicts: dict[int, int] = {}
        self._fault_dense: list[np.ndarray] = []
        self._benign_dense: list[np.ndarray] = []
        self._fault_hyb: list[np.ndarray] = []
        self._benign_hyb: list[np.ndarray] = []
        self._fault_dense_mat: np.ndarray | None = None
        self._benign_dense_mat: np.ndarray | None = None
        self._ridge_w: np.ndarray | None = None
        self._ridge_center: np.ndarray | None = None

        self._threshold: float = self.cfg.base_threshold
        self._ewma_alerts: float = 0.0
        self._ewma_fps: float = 0.0
        self._consec_fps: int = 0
        self._verdict_version: int = 0
        # Cached static adapted logit z_static(tid) per verdict version (before window-specific behavioral boost)
        self._static_logit_cache: dict[int, tuple[int, float]] = {}

        # Strictly causal normal-window diversity baseline (updated ONLY in observe_normal!)
        self._ewma_nu: float | None = None
        self._last_nu: int = 1

    def load_target_cold_outputs(
        self,
        dense_embs: np.ndarray,
        hyb_embs: np.ndarray,
        z_sev34: np.ndarray,
        z_yesno: np.ndarray,
        z_src: np.ndarray,
    ) -> None:
        self._dense_embs = dense_embs.astype(np.float32)
        self._hyb_embs = hyb_embs.astype(np.float32)
        c = self.cfg
        self._base_logits = (
            c.w_sev34 * z_sev34 + c.w_yesno * z_yesno + c.w_src * z_src
        ).astype(np.float32)

    def reset_for_target(self, templates: list[str]) -> None:
        self._verdicts = {}
        self._fault_dense = []
        self._benign_dense = []
        self._fault_hyb = []
        self._benign_hyb = []
        self._fault_dense_mat = None
        self._benign_dense_mat = None
        self._ridge_w = None
        self._ridge_center = None
        self._threshold = self.cfg.base_threshold
        self._ewma_alerts = 0.0
        self._ewma_fps = 0.0
        self._consec_fps = 0
        self._verdict_version = 0
        self._static_logit_cache = {}
        self._ewma_nu = None
        self._last_nu = 1

    def _refit_ridge(self) -> None:
        n_pos = len(self._fault_hyb)
        n_neg = len(self._benign_hyb)
        if self.cfg.ridge_weight <= 0.0 or n_neg < self.cfg.ridge_min_neg:
            self._ridge_w = None
            self._ridge_center = None
            return

        pos_blocks: list[np.ndarray] = []
        pos_weights: list[np.ndarray] = []
        if n_pos > 0:
            pos_blocks.append(np.vstack(self._fault_hyb).astype(np.float64))
            pos_weights.append(np.ones(n_pos, dtype=np.float64))
        if self._src_anchors is not None and self.cfg.source_anchor_weight > 0.0:
            fade = self.cfg.source_anchor_weight / (1.0 + 0.5 * n_pos)
            n_anc = len(self._src_anchors)
            pos_blocks.append(self._src_anchors.astype(np.float64))
            pos_weights.append(np.full(n_anc, fade * max(n_pos, 2) / n_anc, dtype=np.float64))

        if not pos_blocks:
            self._ridge_w = None
            self._ridge_center = None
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
        K[np.diag_indices_from(K)] += self.cfg.ridge_lambda
        alpha = np.linalg.solve(K, yw)
        self._ridge_w = (Xw.T @ alpha).astype(np.float32)
        self._ridge_center = center.astype(np.float32)

    def _static_logit(self, tid: int) -> float:
        cached = self._static_logit_cache.get(tid)
        if cached is not None and cached[0] == self._verdict_version:
            return cached[1]
        assert self._base_logits is not None and self._dense_embs is not None and self._hyb_embs is not None
        z = float(self._base_logits[tid])

        # 1. Hybrid lexical+semantic source-anchored Ridge
        if self._ridge_w is not None and self._ridge_center is not None:
            delta = float(np.dot(self._ridge_w, self._hyb_embs[tid] - self._ridge_center))
            z += self.cfg.ridge_weight * float(np.clip(delta, -1.5, 1.5))

        # 2. Conservative dense prototypes
        e = self._dense_embs[tid]
        if self._fault_dense_mat is not None and self.cfg.pos_proto_alpha > 0.0:
            cp = float((self._fault_dense_mat @ e).max())
            if cp > self.cfg.pos_proto_sim_floor:
                z += self.cfg.pos_proto_alpha * (cp - self.cfg.pos_proto_sim_floor) / (
                    1.0 - self.cfg.pos_proto_sim_floor + 1e-6
                )

        if self._benign_dense_mat is not None and self.cfg.neg_proto_alpha > 0.0:
            cn = float((self._benign_dense_mat @ e).max())
            if cn > self.cfg.neg_proto_sim_floor:
                z -= self.cfg.neg_proto_alpha * (cn - self.cfg.neg_proto_sim_floor) / (
                    1.0 - self.cfg.neg_proto_sim_floor + 1e-6
                )

        self._static_logit_cache[tid] = (self._verdict_version, z)
        return z

    def predict_window(self, window_tids: np.ndarray, window_idx: int) -> WindowPrediction:
        uniq, counts = np.unique(window_tids, return_counts=True)
        nu = len(uniq)
        self._last_nu = nu

        # Fast check for any confirmed fault first (0 new verdicts, 100% precision)
        for idx in range(nu):
            tid = int(uniq[idx])
            if self._verdicts.get(tid) == 1:
                return WindowPrediction(is_anomalous=True, score=1.0, suspect_tids=[tid])

        # Strictly causal normal-window diversity collapse term (0 before first normal window)
        b_div = 0.0
        if self.cfg.w_div > 0.0 and self._ewma_nu is not None:
            rel_nu = nu / (self._ewma_nu + 1.0)
            b_div = self.cfg.w_div * float(np.clip(-math.log(rel_nu + 0.15), -1.5, 2.0))

        best_score = 0.0
        candidates: list[tuple[float, int]] = []
        w_burst = self.cfg.w_burst
        thr = self._threshold

        z_gate = self.cfg.behavioral_z_gate
        for idx in range(nu):
            tid = int(uniq[idx])
            if self._verdicts.get(tid) == 0:
                continue
            z_stat = self._static_logit(tid)
            z = z_stat
            # Gate behavioral boost strictly to semantically suspicious templates (z_stat >= z_gate)
            if z_stat >= z_gate:
                z += b_div
                if w_burst > 0.0:
                    cnt = int(counts[idx])
                    if cnt >= 2:
                        b_cnt = math.log1p(cnt) - 1.0
                        if b_cnt > 0.0:
                            z += w_burst * b_cnt
            p = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))
            if p > best_score:
                best_score = p
            if p >= thr:
                candidates.append((p, tid))

        if candidates:
            candidates.sort(reverse=True)
            suspects = [tid for _, tid in candidates[: self.cfg.max_suspects_per_alert]]
            return WindowPrediction(is_anomalous=True, score=candidates[0][0], suspect_tids=suspects)

        return WindowPrediction(is_anomalous=False, score=best_score, suspect_tids=[])

    def update_from_verdicts(
        self,
        window_tids: np.ndarray,
        new_verdicts: dict[int, int],
        window_idx: int,
    ) -> None:
        assert self._dense_embs is not None and self._hyb_embs is not None
        had_confirmed_fault = any(self._verdicts.get(int(t)) == 1 for t in window_tids)

        if new_verdicts:
            for tid, v in new_verdicts.items():
                self._verdicts[tid] = v
                if v == 1:
                    self._fault_dense.append(self._dense_embs[tid])
                    self._fault_hyb.append(self._hyb_embs[tid])
                else:
                    self._benign_dense.append(self._dense_embs[tid])
                    self._benign_hyb.append(self._hyb_embs[tid])
            self._verdict_version += 1
            self._fault_dense_mat = np.vstack(self._fault_dense) if self._fault_dense else None
            self._benign_dense_mat = np.vstack(self._benign_dense) if self._benign_dense else None
            self._refit_ridge()

        is_observed_fp = (not had_confirmed_fault) and bool(new_verdicts) and all(
            v == 0 for v in new_verdicts.values()
        )
        d = self.cfg.fdr_ewma_decay
        self._ewma_alerts = d * self._ewma_alerts + 1.0
        self._ewma_fps = d * self._ewma_fps + (1.0 if is_observed_fp else 0.0)
        est_fdr = self._ewma_fps / (self._ewma_alerts + self.cfg.fdr_prior_n)

        if is_observed_fp:
            self._consec_fps += 1
            if est_fdr > self.cfg.target_fdr or self._consec_fps >= 4:
                self._threshold = min(self.cfg.max_threshold, self._threshold + self.cfg.fdr_step_up)
        else:
            self._consec_fps = 0
            if est_fdr < self.cfg.target_fdr * 0.6:
                self._threshold = max(
                    self.cfg.base_threshold,
                    self._threshold - self.cfg.fdr_step_down,
                )

    def observe_normal(self, window_tids: np.ndarray, window_idx: int) -> None:
        # Strictly update normal-window diversity baseline ONLY on predicted-normal windows!
        if self._ewma_nu is None:
            self._ewma_nu = float(self._last_nu)
        else:
            d = self.cfg.ewma_nu_decay
            self._ewma_nu = d * self._ewma_nu + (1.0 - d) * float(self._last_nu)

        if self._threshold > self.cfg.base_threshold:
            self._threshold = max(
                self.cfg.base_threshold,
                self._threshold - self.cfg.normal_relax_rate,
            )
