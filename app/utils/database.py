"""
database.py
TerraVision AI - SQLite Generation History Database

Stores generation metadata and image file paths locally without storing
large image BLOBs inside SQLite. Explicitly closes connections after each
operation to prevent Windows file-lock issues.
"""

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_DB_PATH = os.path.join(PROJECT_ROOT, "outputs", "app_history", "terravision_history.db")


@contextmanager
def open_db(db_path=DEFAULT_DB_PATH):
    """Context manager that opens, initializes, commits/rollbacks, and closes SQLite."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        init_db(conn)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(conn):
    """Creates the generations table if it does not already exist."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS generations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            original_filename TEXT NOT NULL,
            original_path TEXT NOT NULL,
            generated_path TEXT NOT NULL,
            output_format TEXT NOT NULL DEFAULT 'PNG',
            input_width INTEGER,
            input_height INTEGER,
            output_width INTEGER,
            output_height INTEGER,
            timestamp TEXT NOT NULL,
            duration_sec REAL NOT NULL,
            checkpoint_path TEXT NOT NULL,
            device_used TEXT NOT NULL
        )
        """
    )


def add_generation_record(
    original_filename,
    original_path,
    generated_path,
    output_format,
    input_width,
    input_height,
    output_width,
    output_height,
    duration_sec,
    checkpoint_path,
    device_used,
    db_path=DEFAULT_DB_PATH,
):
    """Inserts a generation record and returns the new row ID."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open_db(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO generations (
                original_filename, original_path, generated_path, output_format,
                input_width, input_height, output_width, output_height,
                timestamp, duration_sec, checkpoint_path, device_used
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                original_filename,
                original_path,
                generated_path,
                output_format,
                input_width,
                input_height,
                output_width,
                output_height,
                timestamp,
                round(float(duration_sec), 4),
                checkpoint_path,
                device_used,
            ),
        )
        return cursor.lastrowid


def list_generations(limit=100, db_path=DEFAULT_DB_PATH):
    """Returns recent generation records ordered newest-first."""
    with open_db(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM generations ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_generation_count(db_path=DEFAULT_DB_PATH):
    """Returns total number of stored generation records."""
    with open_db(db_path) as conn:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM generations").fetchone()
    return int(row["cnt"]) if row else 0


def delete_generation_record(record_id, db_path=DEFAULT_DB_PATH):
    """Deletes a single generation record by ID."""
    with open_db(db_path) as conn:
        conn.execute("DELETE FROM generations WHERE id = ?", (record_id,))


def clear_history(db_path=DEFAULT_DB_PATH):
    """Deletes all generation records from the SQLite database."""
    with open_db(db_path) as conn:
        conn.execute("DELETE FROM generations")
