"""SQLite persistence and CSV/JSON result exporters for NeuroHome."""
from __future__ import annotations

import csv
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from backend.config import APPLIANCE_METADATA, DB_PATH, RESULTS_DIR


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_conn(db_path: Path = DB_PATH):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    with get_conn(db_path) as conn:
        cur = conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS dataset_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                dataset_root TEXT NOT NULL,
                total_participants INTEGER NOT NULL,
                total_files INTEGER NOT NULL,
                valid_files INTEGER NOT NULL,
                error_files INTEGER NOT NULL,
                report_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS training_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                appliance TEXT NOT NULL,
                model_name TEXT NOT NULL,
                runtime_engine TEXT NOT NULL,
                epochs INTEGER NOT NULL,
                batch_size INTEGER NOT NULL,
                learning_rate REAL NOT NULL,
                debug_mode INTEGER NOT NULL,
                train_samples INTEGER NOT NULL,
                val_samples INTEGER NOT NULL,
                test_samples INTEGER NOT NULL,
                best_val_acc REAL,
                training_time_sec REAL,
                status TEXT NOT NULL,
                history_json TEXT
            );

            CREATE TABLE IF NOT EXISTS model_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                appliance TEXT NOT NULL,
                model_name TEXT NOT NULL,
                runtime_engine TEXT NOT NULL,
                debug_mode INTEGER NOT NULL,
                epoch_accuracy REAL,
                epoch_precision REAL,
                epoch_recall REAL,
                epoch_f1 REAL,
                command_accuracy REAL,
                command_precision REAL,
                command_recall REAL,
                command_f1 REAL,
                confusion_matrix_json TEXT,
                training_time_sec REAL,
                inference_time_ms REAL,
                calibration_temp REAL,
                notes TEXT
            );

            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                appliance TEXT NOT NULL,
                model_name TEXT NOT NULL,
                source_file TEXT NOT NULL,
                input_mode TEXT NOT NULL,
                predicted_stimulus INTEGER NOT NULL,
                predicted_command TEXT NOT NULL,
                true_stimulus INTEGER,
                true_command TEXT,
                confidence REAL NOT NULL,
                confidence_category TEXT NOT NULL,
                entropy REAL,
                conformal_set_json TEXT,
                trials_used INTEGER NOT NULL,
                stability_score REAL NOT NULL,
                latency_ms REAL NOT NULL,
                probabilities_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS confidence_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                prediction_id INTEGER,
                appliance TEXT NOT NULL,
                confidence REAL NOT NULL,
                category TEXT NOT NULL,
                accepted INTEGER NOT NULL,
                action_status TEXT NOT NULL,
                reason TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS dynamic_stopping_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                prediction_id INTEGER,
                appliance TEXT NOT NULL,
                trials_used INTEGER NOT NULL,
                max_trials INTEGER NOT NULL,
                stopped_early INTEGER NOT NULL,
                stability_score REAL NOT NULL,
                predicted_stimulus INTEGER NOT NULL,
                decision TEXT NOT NULL,
                reason TEXT NOT NULL,
                progression_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS risk_decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                appliance TEXT NOT NULL,
                command_code TEXT NOT NULL,
                risk_level TEXT NOT NULL,
                confidence REAL NOT NULL,
                stability_score REAL NOT NULL,
                safety_approved INTEGER NOT NULL,
                requires_confirmation INTEGER NOT NULL,
                decision TEXT NOT NULL,
                reason TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS agent_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                appliance TEXT NOT NULL,
                goal TEXT NOT NULL,
                mode TEXT NOT NULL,
                status TEXT NOT NULL,
                final_decision TEXT NOT NULL,
                explanation TEXT NOT NULL,
                plan_json TEXT NOT NULL,
                reflection_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS agent_tool_calls (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                session_id TEXT NOT NULL,
                step_index INTEGER NOT NULL,
                tool_name TEXT NOT NULL,
                args_json TEXT NOT NULL,
                result_json TEXT NOT NULL,
                status TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS agent_memory (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                session_id TEXT NOT NULL,
                appliance TEXT NOT NULL,
                memory_type TEXT NOT NULL,
                summary TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS appliance_states (
                appliance TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                current_state TEXT NOT NULL,
                last_command TEXT,
                risk_level TEXT NOT NULL,
                status_indicator TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                details_json TEXT
            );

            CREATE TABLE IF NOT EXISTS appliance_command_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                appliance TEXT NOT NULL,
                command_code TEXT NOT NULL,
                command_label TEXT NOT NULL,
                previous_state TEXT NOT NULL,
                new_state TEXT NOT NULL,
                executed INTEGER NOT NULL,
                safety_status TEXT NOT NULL,
                source TEXT NOT NULL,
                notes TEXT
            );

            CREATE TABLE IF NOT EXISTS experiment_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                experiment_id TEXT NOT NULL,
                experiment_name TEXT NOT NULL,
                appliance TEXT NOT NULL,
                model_name TEXT NOT NULL,
                debug_mode INTEGER NOT NULL,
                metrics_json TEXT NOT NULL
            );
            """
        )

        # Seed default appliance states if table is empty
        cur.execute("SELECT COUNT(*) AS c FROM appliance_states")
        if cur.fetchone()["c"] == 0:
            now = utc_now_iso()
            for app_key, meta in APPLIANCE_METADATA.items():
                cur.execute(
                    """
                    INSERT INTO appliance_states
                    (appliance, display_name, current_state, last_command, risk_level, status_indicator, updated_at, details_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        app_key,
                        meta["display_name"],
                        meta["default_state"],
                        "NONE",
                        meta["risk_level"],
                        "inactive",
                        now,
                        json.dumps({"note": "Initial simulated state", "temperature_c": 24 if app_key == "AirConditioner" else None}),
                    ),
                )


def append_csv_row(filename: str, fieldnames: List[str], row: Dict[str, Any]) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / filename
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})
    return path


def insert_row(table: str, data: Dict[str, Any]) -> int:
    cols = ", ".join(data.keys())
    placeholders = ", ".join(["?"] * len(data))
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute(f"INSERT INTO {table} ({cols}) VALUES ({placeholders})", list(data.values()))
        return int(cur.lastrowid)


def query_rows(sql: str, params: Iterable[Any] = ()) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute(sql, tuple(params))
        return [dict(r) for r in cur.fetchall()]
