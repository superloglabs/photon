"""photon_runtime: masker and adapter match the research implementation used for the paper."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reproduction"))

from photon_repro.champion import ChampionV4Config, PhotonChampionV4, build_stateless_hybrid_features  # noqa: E402
from photon_repro.masking import FastMasker  # noqa: E402
from photon_runtime.adapter import OnlineAdapter  # noqa: E402
from photon_runtime.masker import Masker  # noqa: E402

LINES = [
    "ciod: failed to read message prefix on control stream (CioStream socket to 172.16.96.116:33569",
    "data storage interrupt.. 0",
    "data storage interrupt.. 1",
    "kernel: Out of Memory: Killed process 12345 (java)",
    "pbs_mom: Bad file descriptor (9) in tm_request, job 1234.ladmin2 not running",
    "instruction cache parity error corrected",
    "   leading and trailing   spaces   ",
    "",
    "status=0x0 errors=00000000 count=0 zero",
]


def test_masker_matches_research_c_masker():
    ours = Masker(preserve_zero=True, max_chars=10_000).mask(LINES)
    _, _, off, out, n = FastMasker().mask_batch_bytes(
        ("\n".join(LINES) + "\n").encode("latin-1"), system=None, n_lines_hint=len(LINES) + 4, preserve_zero=True
    )
    ref = [out[off[i] : off[i + 1]].decode("latin-1") for i in range(n)]
    norm = Masker(preserve_zero=True, max_chars=10_000)
    # Runtime collapses internal whitespace; compare on lines without runs of spaces.
    for line, a, b in zip(LINES, ours, ref):
        if "  " not in line:
            assert a == b, (line, a, b)
    assert norm.mask(["data storage interrupt.. 0"]) == ["data storage interrupt.. <0>"]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_adapter_matches_champion(seed):
    rng = np.random.default_rng(seed)
    M, D = 60, 384
    tpls = [f"svc{i % 7} event {i} {'error' if i % 9 == 0 else 'ok'}" for i in range(M)]
    dense = rng.normal(size=(M, D)).astype(np.float32)
    dense /= np.linalg.norm(dense, axis=1, keepdims=True)
    hyb = build_stateless_hybrid_features(tpls, dense)
    z = [rng.normal(scale=2.0, size=M).astype(np.float32) for _ in range(3)]
    anchors = build_stateless_hybrid_features(tpls[:5], dense[:5])
    cfg = ChampionV4Config(base_threshold=0.85, behavioral_z_gate=0.5, max_threshold=0.99)
    truth = (rng.random(M) < 0.15).astype(int)

    ref = PhotonChampionV4(cfg, source_fault_anchors_hyb=anchors)
    ref.load_target_cold_outputs(dense, hyb, *z)
    ref.reset_for_target(tpls)
    ours = OnlineAdapter(dict(cfg.__dict__), anchors)
    ours.add_templates(dense, hyb, *z)

    for w in range(400):
        win = rng.integers(0, M, size=100)
        a = ref.predict_window(win, w)
        u, c = np.unique(win, return_counts=True)
        counts = {int(x): int(y) for x, y in zip(u, c)}
        b = ours.predict(counts)
        assert (a.is_anomalous, a.suspect_tids) == (b.is_anomalous, b.suspect_tids)
        assert a.score == pytest.approx(b.score, abs=1e-6)
        if a.is_anomalous:
            nv = {t: int(truth[t]) for t in a.suspect_tids if t not in ref._verdicts}
            ref.update_from_verdicts(win, nv, w)
            ours.update_from_verdicts(list(counts), nv)
        else:
            ref.observe_normal(win, w)
            ours.observe_normal()
        assert ref._threshold == pytest.approx(ours.threshold)


def test_masker_survives_hostile_input():
    m = Masker()
    lines = ["\ud800 lone surrogate", "\udcff escaped byte", "nul\x00byte", "x" * 20000, "." * 5000, "", "\n\n"]
    out = m.mask(lines)
    assert len(out) == len(lines)
    assert all(len(o) <= 3 * 400 for o in out)


@pytest.mark.skipif(not os.environ.get("PHOTON_MODEL"), reason="set PHOTON_MODEL to a model dir or HF repo id")
def test_end_to_end_sample_log(tmp_path):
    sys.path.insert(0, str(ROOT / "examples"))
    import make_sample_log

    from photon_runtime import PhotonDetector

    make_sample_log.main()
    det = PhotonDetector.from_pretrained(os.environ["PHOTON_MODEL"], header_fields=2)
    fault = lambda t: "exhausted" in t or "refused" in t  # noqa: E731
    with open(ROOT / "examples" / "sample.log") as f:
        alerts = [r.index for r in det.run((ln.rstrip("\n") for ln in f), investigator=fault) if r.is_alert]
    assert 300 in alerts  # first outage window (lines 30000-30099)
    assert not [w for w in alerts if w < 300]  # no alerts during normal traffic
