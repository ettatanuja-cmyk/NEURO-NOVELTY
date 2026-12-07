"""Generate, persist, and retrieve the Dataset Inspection Report."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from backend.config import RESULTS_DIR
from backend.database.database import insert_row, query_rows, utc_now_iso
from backend.dataset.inspector import inspect_dataset

REPORT_PATH = RESULTS_DIR / "dataset_report.json"


def generate_dataset_report(dataset_root: Optional[str] = None, verify_all_files: bool = True) -> Dict[str, Any]:
    report = inspect_dataset(dataset_root=dataset_root, verify_all_files=verify_all_files)
    report["generated_at"] = utc_now_iso()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    insert_row(
        "dataset_reports",
        {
            "created_at": report["generated_at"],
            "dataset_root": report["dataset_root"],
            "total_participants": report["total_participants"],
            "total_files": report["total_files"],
            "valid_files": report["valid_eeg_files"],
            "error_files": report["error_files_count"] + report["unsupported_files_count"],
            "report_json": json.dumps(report),
        },
    )
    return report


def get_cached_dataset_report() -> Optional[Dict[str, Any]]:
    if REPORT_PATH.exists():
        try:
            return json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    rows = query_rows("SELECT report_json FROM dataset_reports ORDER BY id DESC LIMIT 1")
    if rows:
        return json.loads(rows[0]["report_json"])
    return None
