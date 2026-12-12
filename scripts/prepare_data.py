"""Clean the raw UCI file and write data/bank_clean.csv plus a small manifest."""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402
from src.prep import clean  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if not C.DATA_RAW.exists():
        raise SystemExit(
            "raw file missing: run scripts/download_data.py first")

    raw = pd.read_csv(C.DATA_RAW, sep=";")
    cleaned = clean(raw)
    C.DATA_CLEAN.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(C.DATA_CLEAN, index=True, index_label="row_id")

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_file": C.DATA_RAW.name,
        "source_sha256": sha256(C.DATA_RAW),
        "rows_raw": int(len(raw)),
        "exact_duplicates_removed": int(len(raw) - len(cleaned)),
        "rows_clean": int(len(cleaned)),
        "dropped_columns": ["duration"],
        "features": C.FEATURES,
        "target": C.TARGET,
        "positive_rate": round(float(cleaned[C.TARGET].mean()), 6),
        "clean_sha256": sha256(C.DATA_CLEAN),
        "steps": [
            "rename '.' to '_'",
            "remove exact duplicate rows",
            "drop duration (known only after the call)",
            "map target yes/no to 1/0",
            "enforce types and column order",
        ],
        "note": "Row-wise cleaning only. No split, scaling or encoding here.",
    }
    (C.DATA_CLEAN.parent / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"wrote {C.DATA_CLEAN.name}: {len(cleaned)} rows, "
          f"{cleaned[C.TARGET].mean():.2%} positive")


if __name__ == "__main__":
    main()
