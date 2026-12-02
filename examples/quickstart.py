"""Run Photon over examples/sample.log with a stand-in investigator.

  python examples/quickstart.py [--auto] [--model superloglabs/photon-1.0]

The first run writes examples/sample.log (synthetic, see make_sample_log.py).

Photon names one suspect template per alert. The investigator decides whether that template is a real
fault; its verdict is cached and Photon adapts. Here the investigator is a placeholder that asks you on
the terminal (or, with --auto, answers by keyword). In production this is an LLM agent or an on-call
engineer looking at the surrounding logs.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from photon_runtime import PhotonDetector  # noqa: E402

AUTO_FAULT = re.compile(r"(?i)\b(failed|refused|exhausted|503|aborted|breaker opened)\b")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="superloglabs/photon-1.0")
    ap.add_argument("--log", type=Path, default=Path(__file__).with_name("sample.log"))
    ap.add_argument("--auto", action="store_true", help="keyword stand-in instead of asking on the terminal")
    a = ap.parse_args()

    def investigator(template: str) -> bool:
        if a.auto:
            verdict = bool(AUTO_FAULT.search(template))
            print(f"    investigator: {'FAULT ' if verdict else 'benign'}  {template}")
            return verdict
        ans = input(f"    Is this a fault? [y/n]  {template}\n    > ").strip().lower()
        return ans.startswith("y")

    if not a.log.exists():
        from make_sample_log import main as make_sample

        make_sample()

    # Drop the timestamp and host columns; Photon only needs the message.
    det = PhotonDetector.from_pretrained(a.model, header_fields=2)
    with open(a.log) as f:
        for res in det.run((ln.rstrip("\n") for ln in f), investigator=investigator):
            if res.is_alert:
                s = res.suspects[0]
                first_line = res.index * det.window_size
                print(f"alert  window {res.index:4d} (lines {first_line}-{first_line + res.n_lines - 1})  "
                      f"score {res.score:.3f}  suspect: {s.template}")
    st = det.stats
    print(f"\n{st.lines:,} lines, {st.windows} windows, {st.alerts} alerts, "
          f"{st.verdicts_requested} investigator calls, {st.templates} distinct templates, "
          f"{st.total_seconds:.2f} s on one thread")


if __name__ == "__main__":
    main()
