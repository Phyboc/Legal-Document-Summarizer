"""Freeze the outcome detector and refuse silent drift.

The outcome metric is only comparable across models if the rule that decides
"the summary states this court's order" never changes between runs. This script
records a version tag and the SHA-256 of every file the decision depends on.

    python scripts/freeze_outcome_detector.py --version outcome-detector-v1
    python scripts/freeze_outcome_detector.py --check

``--check`` exits 1 when any frozen file changed. When that happens the rule
changed: bump the version, rescore every stored run (scripts/rescore_all_outcomes.py)
and regenerate the comparison subset (scripts/run_outcome_comparison.py subset).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

FREEZE_PATH = _PKG_ROOT / "reports" / "outcome_detector_freeze.json"

# Every file whose contents can change the operative/history decision, plus the
# harness that turns those decisions into a score.
FROZEN_FILES = (
    "src/data/section_detector.py",
    "src/data/section_summary_alignment.py",
    "src/eval/outcome_preservation.py",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def current_digests() -> dict:
    return {name: _sha256(_PKG_ROOT / name) for name in FROZEN_FILES}


def detector_version(digests: dict) -> str:
    """A stable short id for this exact rule set, independent of the tag name."""
    joined = "".join(f"{name}:{digest}" for name, digest in sorted(digests.items()))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def load_freeze(path: Path = FREEZE_PATH) -> dict:
    if not path.exists():
        raise SystemExit(
            f"No freeze record at {path}. Create one first:\n"
            "    python scripts/freeze_outcome_detector.py --version outcome-detector-v1"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", help="Tag name to record, e.g. outcome-detector-v1")
    parser.add_argument("--check", action="store_true",
                        help="Compare the frozen digests with the current files")
    parser.add_argument("--path", type=Path, default=FREEZE_PATH)
    args = parser.parse_args(argv)

    digests = current_digests()

    if args.check:
        frozen = load_freeze(args.path)
        changed = [name for name, digest in digests.items()
                   if frozen["files"].get(name) != digest]
        if changed:
            print("DETECTOR CHANGED since the freeze record:")
            for name in changed:
                print(f"  {name}")
            print(
                "\nThe outcome metric is no longer comparable with stored runs.\n"
                "Bump the version, rescore, and regenerate the comparison subset:\n"
                "    python scripts/freeze_outcome_detector.py --version outcome-detector-v2\n"
                "    python scripts/rescore_all_outcomes.py\n"
                "    python scripts/run_outcome_comparison.py subset"
            )
            return 1
        print(f"Freeze intact: {frozen['version']} ({frozen['detector_version']})")
        return 0

    if not args.version:
        parser.error("--version is required unless --check is given")

    try:
        import subprocess
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=_PKG_ROOT,
                                capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # pragma: no cover - git always present in this repo
        commit = None

    record = {
        "version": args.version,
        "detector_version": detector_version(digests),
        "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": commit,
        "files": digests,
        "note": (
            "No rule changes based on test data. To change the detector, create a "
            "new version and rescore every stored run and comparison subset."
        ),
    }
    args.path.parent.mkdir(parents=True, exist_ok=True)
    args.path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Froze {args.version} ({record['detector_version']}) at {args.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
