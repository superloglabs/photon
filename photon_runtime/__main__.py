"""CLI.

  python -m photon_runtime build-masker
  python -m photon_runtime detect [--model DIR|HF_REPO_ID] [--header-fields N] [--verdicts FILE.json] [LOGFILE|-]

Prints one JSON object per alerted window. Without --verdicts the detector runs zero-shot: it still
alerts and names suspects, but receives no investigator feedback, so it does not adapt to the system.
--verdicts takes a JSON object {masked_template: true|false} standing in for an investigator.
"""

from __future__ import annotations

import argparse
import json
import sys

from .masker import build_masker


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="photon_runtime")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-masker")
    d = sub.add_parser("detect")
    d.add_argument("logfile", nargs="?", default="-")
    d.add_argument("--model", default="superloglabs/photon-1.0", help="local directory or Hugging Face repo id")
    d.add_argument("--revision", default=None, help="Hugging Face revision (tag, branch or commit)")
    d.add_argument("--window-size", type=int, default=100)
    d.add_argument("--header-fields", type=int, default=0, help="leading whitespace fields to drop per line")
    d.add_argument("--verdicts", help="JSON {template: true|false} used as a simulated investigator")
    d.add_argument("--threads", type=int, default=1)
    d.add_argument("--all-windows", action="store_true", help="print every window, not only alerts")
    a = ap.parse_args(argv)

    if a.cmd == "build-masker":
        print(build_masker(force=True))
        return 0

    from .detector import PhotonDetector

    det = PhotonDetector.from_pretrained(
        a.model, num_threads=a.threads, revision=a.revision, window_size=a.window_size, header_fields=a.header_fields
    )
    investigator = None
    if a.verdicts:
        table = json.load(open(a.verdicts))
        investigator = lambda t: table.get(t)  # noqa: E731
    f = sys.stdin if a.logfile == "-" else open(a.logfile, encoding="utf-8", errors="surrogateescape")
    lines = (ln.rstrip("\n") for ln in f)
    for r in det.run(lines, investigator=investigator):
        if r.is_alert or a.all_windows:
            print(json.dumps({
                "window": r.index,
                "alert": r.is_alert,
                "score": round(r.score, 4),
                "suspects": [{"template_id": s.template_id, "template": s.template, "new": s.needs_verdict} for s in r.suspects],
            }), flush=True)
    s = det.stats
    print(json.dumps({"summary": {
        "lines": s.lines, "windows": s.windows, "alerts": s.alerts, "templates": s.templates,
        "verdicts_requested": s.verdicts_requested,
        "seconds_total": round(s.total_seconds, 3), "seconds_new_templates": round(s.cold_seconds, 3),
    }}), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
