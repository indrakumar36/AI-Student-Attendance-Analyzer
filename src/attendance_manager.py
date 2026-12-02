"""SQLite & CSV persistence manager for students and attendance records."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import pandas as pd

from config import (
    ATTENDANCE_COLUMNS,
    ATTENDANCE_CSV,
    DB_PATH,
    STUDENT_COLUMNS,
    STUDENTS_CSV,
    ensure_directories,
)
from src.data_generator import generate_sample_dataset


class AttendanceManager:
    """Manages CRUD, validation, duplicate prevention, and SQLite/CSV persistence."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        ensure_directories()
        self.db_path = Path(db_path)
        self._ensure_schema()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _ensure_schema(self) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS students (
                    student_id TEXT PRIMARY KEY,
                    student_name TEXT NOT NULL,
                    year INTEGER NOT NULL CHECK(year IN (1, 2, 3, 4)),
                    cgpa REAL NOT NULL CHECK(cgpa >= 0.0 AND cgpa <= 10.0),
                    distance_from_campus REAL NOT NULL CHECK(distance_from_campus >= 0.0),
                    hostel_status TEXT NOT NULL CHECK(hostel_status IN ('Yes', 'No')),
                    part_time_job TEXT NOT NULL CHECK(part_time_job IN ('Yes', 'No')),
                    extracurricular_activities TEXT NOT NULL CHECK(extracurricular_activities IN ('Yes', 'No')),
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS attendance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT NOT NULL,
                    date TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('Present', 'Absent')),
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(student_id, date),
                    FOREIGN KEY(student_id) REFERENCES students(student_id) ON DELETE CASCADE
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_attendance_student_date ON attendance(student_id, date);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance(date);"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS app_metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    def initialize_database(self, auto_seed: bool = True) -> None:
        """Populate database from local CSVs or synthetic generator if empty."""
        with self._connection() as conn:
            count = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        if count > 0:
            return

        if STUDENTS_CSV.exists() and ATTENDANCE_CSV.exists():
            students_df = pd.read_csv(STUDENTS_CSV)
            attendance_df = pd.read_csv(ATTENDANCE_CSV)
            self._bulk_load_dataframes(
                students_df,
                attendance_df,
                source_label="Synthetic Sample Dataset (Local CSV)",
            )
        elif auto_seed:
            students_df, attendance_df = generate_sample_dataset(save_csv=True)
            self._bulk_load_dataframes(
                students_df,
                attendance_df,
                source_label="Synthetic Sample Dataset (320 students, 90 working days)",
            )

    def _bulk_load_dataframes(
        self,
        students_df: pd.DataFrame,
        attendance_df: pd.DataFrame,
        source_label: str,
    ) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM attendance")
            conn.execute("DELETE FROM students")
            conn.executemany(
                """
                INSERT INTO students (
                    student_id, student_name, year, cgpa, distance_from_campus,
                    hostel_status, part_time_job, extracurricular_activities
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        str(r["student_id"]).strip(),
                        str(r["student_name"]).strip(),
                        int(r["year"]),
                        float(r["cgpa"]),
                        float(r["distance_from_campus"]),
                        str(r["hostel_status"]).strip(),
                        str(r["part_time_job"]).strip(),
                        str(r["extracurricular_activities"]).strip(),
                    )
                    for _, r in students_df.iterrows()
                ],
            )
            conn.executemany(
                """
                INSERT OR IGNORE INTO attendance (student_id, date, status)
                VALUES (?, ?, ?)
                """,
                [
                    (
                        str(r["student_id"]).strip(),
                        str(r["date"]).strip(),
                        str(r["status"]).strip(),
                    )
                    for _, r in attendance_df.iterrows()
                ],
            )
            conn.execute(
                """
                INSERT INTO app_metadata (key, value) VALUES ('dataset_source', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (source_label,),
            )

    def sync_to_csv(self) -> None:
        """Persist current SQLite state to local CSV backups."""
        students_df = self.get_all_students()
        attendance_df = self.get_all_attendance()
        students_df[STUDENT_COLUMNS].to_csv(STUDENTS_CSV, index=False)
        attendance_df[ATTENDANCE_COLUMNS].to_csv(ATTENDANCE_CSV, index=False)

    def get_metadata(self, key: str, default: str = "") -> str:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT value FROM app_metadata WHERE key = ?", (key,)
            ).fetchone()
            return row["value"] if row else default

    def set_metadata(self, key: str, value: str) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO app_metadata (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, value),
            )

    def reset_to_sample_dataset(self) -> Tuple[int, int]:
        """Regenerate the reproducible synthetic dataset and reload SQLite."""
        students_df, attendance_df = generate_sample_dataset(save_csv=True)
        self._bulk_load_dataframes(
            students_df,
            attendance_df,
            source_label="Synthetic Sample Dataset (320 students, 90 working days)",
        )
        return len(students_df), len(attendance_df)

    # ------------------------------------------------------------------
    # Validation Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def validate_student_payload(
        student_id: str,
        student_name: str,
        year: Any,
        cgpa: Any,
        distance_from_campus: Any,
        hostel_status: str,
        part_time_job: str,
        extracurricular_activities: str,
    ) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
        sid = str(student_id or "").strip().upper()
        name = str(student_name or "").strip()
        if not sid:
            return False, "Student ID cannot be empty.", None
        if len(sid) > 32 or " " in sid:
            return False, "Student ID must be <= 32 characters without spaces.", None
        if not name or len(name) < 2:
            return False, "Student Name must be at least 2 characters.", None

        try:
            year_int = int(year)
        except (TypeError, ValueError):
            return False, "Academic Year must be an integer (1 to 4).", None
        if year_int not in (1, 2, 3, 4):
            return False, "Academic Year must be between 1 and 4.", None

        try:
            cgpa_val = round(float(cgpa), 2)
        except (TypeError, ValueError):
            return False, "CGPA must be a valid number.", None
        if not (0.0 <= cgpa_val <= 10.0):
            return False, "CGPA must be between 0.00 and 10.00.", None

        try:
            dist_val = round(float(distance_from_campus), 2)
        except (TypeError, ValueError):
            return False, "Distance from Campus must be a valid number.", None
        if dist_val < 0.0 or dist_val > 500.0:
            return False, "Distance from Campus must be between 0 and 500 km.", None

        def _norm_yes_no(val: Any) -> Optional[str]:
            s = str(val).strip().lower()
            if s in ("yes", "y", "1", "true"):
                return "Yes"
            if s in ("no", "n", "0", "false"):
                return "No"
            return None

        hostel = _norm_yes_no(hostel_status)
        job = _norm_yes_no(part_time_job)
        extra = _norm_yes_no(extracurricular_activities)
        if hostel is None or job is None or extra is None:
            return False, "Hostel Status, Part-time Job, and Extracurricular must be Yes or No.", None

        return True, "Valid", {
            "student_id": sid,
            "student_name": name,
            "year": year_int,
            "cgpa": cgpa_val,
            "distance_from_campus": dist_val,
            "hostel_status": hostel,
            "part_time_job": job,
            "extracurricular_activities": extra,
        }

    # ------------------------------------------------------------------
    # Student CRUD
    # ------------------------------------------------------------------
    def get_all_students(self) -> pd.DataFrame:
        with self._connection() as conn:
            df = pd.read_sql_query(
                f"SELECT {', '.join(STUDENT_COLUMNS)} FROM students ORDER BY student_id ASC",
                conn,
            )
        return df

    def get_student(self, student_id: str) -> Optional[Dict[str, Any]]:
        sid = str(student_id).strip().upper()
        with self._connection() as conn:
            row = conn.execute(
                f"SELECT {', '.join(STUDENT_COLUMNS)} FROM students WHERE student_id = ?",
                (sid,),
            ).fetchone()
            return dict(row) if row else None

    def add_student(
        self,
        student_id: str,
        student_name: str,
        year: int,
        cgpa: float,
        distance_from_campus: float,
        hostel_status: str,
        part_time_job: str,
        extracurricular_activities: str,
        sync_csv: bool = True,
    ) -> Tuple[bool, str]:
        ok, msg, cleaned = self.validate_student_payload(
            student_id,
            student_name,
            year,
            cgpa,
            distance_from_campus,
            hostel_status,
            part_time_job,
            extracurricular_activities,
        )
        if not ok or cleaned is None:
            return False, msg

        if self.get_student(cleaned["student_id"]) is not None:
            return False, f"Duplicate Student ID '{cleaned['student_id']}' already exists."

        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO students (
                    student_id, student_name, year, cgpa, distance_from_campus,
                    hostel_status, part_time_job, extracurricular_activities
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cleaned["student_id"],
                    cleaned["student_name"],
                    cleaned["year"],
                    cleaned["cgpa"],
                    cleaned["distance_from_campus"],
                    cleaned["hostel_status"],
                    cleaned["part_time_job"],
                    cleaned["extracurricular_activities"],
                ),
            )
        if sync_csv:
            self.sync_to_csv()
        return True, f"Student '{cleaned['student_id']} - {cleaned['student_name']}' added successfully."

    def update_student(
        self,
        student_id: str,
        student_name: str,
        year: int,
        cgpa: float,
        distance_from_campus: float,
        hostel_status: str,
        part_time_job: str,
        extracurricular_activities: str,
        sync_csv: bool = True,
    ) -> Tuple[bool, str]:
        ok, msg, cleaned = self.validate_student_payload(
            student_id,
            student_name,
            year,
            cgpa,
            distance_from_campus,
            hostel_status,
            part_time_job,
            extracurricular_activities,
        )
        if not ok or cleaned is None:
            return False, msg

        if self.get_student(cleaned["student_id"]) is None:
            return False, f"Student '{cleaned['student_id']}' was not found."

        with self._connection() as conn:
            conn.execute(
                """
                UPDATE students
                SET student_name = ?, year = ?, cgpa = ?, distance_from_campus = ?,
                    hostel_status = ?, part_time_job = ?, extracurricular_activities = ?
                WHERE student_id = ?
                """,
                (
                    cleaned["student_name"],
                    cleaned["year"],
                    cleaned["cgpa"],
                    cleaned["distance_from_campus"],
                    cleaned["hostel_status"],
                    cleaned["part_time_job"],
                    cleaned["extracurricular_activities"],
                    cleaned["student_id"],
                ),
            )
        if sync_csv:
            self.sync_to_csv()
        return True, f"Student '{cleaned['student_id']}' updated successfully."

    def delete_student(self, student_id: str, sync_csv: bool = True) -> Tuple[bool, str]:
        sid = str(student_id).strip().upper()
        if self.get_student(sid) is None:
            return False, f"Student '{sid}' does not exist."
        with self._connection() as conn:
            conn.execute("DELETE FROM students WHERE student_id = ?", (sid,))
        if sync_csv:
            self.sync_to_csv()
        return True, f"Student '{sid}' and associated attendance records deleted."

    # ------------------------------------------------------------------
    # Attendance CRUD & Tracking
    # ------------------------------------------------------------------
    def get_all_attendance(self) -> pd.DataFrame:
        with self._connection() as conn:
            df = pd.read_sql_query(
                "SELECT student_id, date, status FROM attendance ORDER BY date ASC, student_id ASC",
                conn,
            )
        return df

    def get_attendance_by_date(self, date_str: str) -> pd.DataFrame:
        with self._connection() as conn:
            df = pd.read_sql_query(
                """
                SELECT s.student_id, s.student_name, s.year, a.date, a.status
                FROM attendance a
                JOIN students s ON a.student_id = s.student_id
                WHERE a.date = ?
                ORDER BY s.student_id ASC
                """,
                conn,
                params=(date_str,),
            )
        return df

    def get_student_attendance_history(self, student_id: str) -> pd.DataFrame:
        sid = str(student_id).strip().upper()
        with self._connection() as conn:
            df = pd.read_sql_query(
                """
                SELECT date, status, updated_at
                FROM attendance
                WHERE student_id = ?
                ORDER BY date DESC
                """,
                conn,
                params=(sid,),
            )
        return df

    @staticmethod
    def _validate_date_and_status(date_str: str, status: str) -> Tuple[bool, str, str, str]:
        try:
            parsed_date = datetime.strptime(str(date_str).strip(), "%Y-%m-%d").date().isoformat()
        except ValueError:
            return False, "Date must be in YYYY-MM-DD format.", "", ""
        norm_status = str(status).strip().capitalize()
        if norm_status not in ("Present", "Absent"):
            return False, "Attendance status must be 'Present' or 'Absent'.", "", ""
        return True, "Valid", parsed_date, norm_status

    def record_attendance(
        self,
        student_id: str,
        date_str: str,
        status: str,
        allow_update: bool = False,
        sync_csv: bool = True,
    ) -> Tuple[bool, str]:
        sid = str(student_id).strip().upper()
        if self.get_student(sid) is None:
            return False, f"Student '{sid}' does not exist."

        ok, msg, valid_date, valid_status = self._validate_date_and_status(date_str, status)
        if not ok:
            return False, msg

        with self._connection() as conn:
            existing = conn.execute(
                "SELECT status FROM attendance WHERE student_id = ? AND date = ?",
                (sid, valid_date),
            ).fetchone()

            if existing is not None:
                if not allow_update:
                    return (
                        False,
                        f"Duplicate prevented: Attendance for '{sid}' on {valid_date} is already marked as '{existing['status']}'. Use Update mode to modify.",
                    )
                conn.execute(
                    """
                    UPDATE attendance
                    SET status = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE student_id = ? AND date = ?
                    """,
                    (valid_status, sid, valid_date),
                )
                action_msg = f"Updated '{sid}' on {valid_date} from '{existing['status']}' to '{valid_status}'."
            else:
                conn.execute(
                    "INSERT INTO attendance (student_id, date, status) VALUES (?, ?, ?)",
                    (sid, valid_date, valid_status),
                )
                action_msg = f"Recorded '{valid_status}' for '{sid}' on {valid_date}."

        if sync_csv:
            self.sync_to_csv()
        return True, action_msg

    def bulk_record_attendance(
        self,
        date_str: str,
        records: Dict[str, str],
        overwrite: bool = False,
        sync_csv: bool = True,
    ) -> Tuple[int, int, str]:
        """Bulk mark attendance for a date. Returns (inserted_or_updated, skipped, message)."""
        try:
            valid_date = datetime.strptime(str(date_str).strip(), "%Y-%m-%d").date().isoformat()
        except ValueError:
            return 0, len(records), "Invalid date format."

        processed = 0
        skipped = 0
        with self._connection() as conn:
            for sid_raw, st_raw in records.items():
                sid = str(sid_raw).strip().upper()
                norm_status = str(st_raw).strip().capitalize()
                if norm_status not in ("Present", "Absent"):
                    skipped += 1
                    continue
                existing = conn.execute(
                    "SELECT id FROM attendance WHERE student_id = ? AND date = ?",
                    (sid, valid_date),
                ).fetchone()
                if existing is not None:
                    if overwrite:
                        conn.execute(
                            """
                            UPDATE attendance
                            SET status = ?, updated_at = CURRENT_TIMESTAMP
                            WHERE student_id = ? AND date = ?
                            """,
                            (norm_status, sid, valid_date),
                        )
                        processed += 1
                    else:
                        skipped += 1
                else:
                    conn.execute(
                        "INSERT INTO attendance (student_id, date, status) VALUES (?, ?, ?)",
                        (sid, valid_date, norm_status),
                    )
                    processed += 1

        if sync_csv and processed > 0:
            self.sync_to_csv()
        return processed, skipped, f"Processed {processed} records for {valid_date} ({skipped} skipped)."

    # ------------------------------------------------------------------
    # CSV Import Helpers
    # ------------------------------------------------------------------
    def import_students_csv(
        self, df: pd.DataFrame, mode: str = "merge", sync_csv: bool = True
    ) -> Tuple[bool, str, Dict[str, int]]:
        """Import student records from a DataFrame.

        mode: 'merge' (adds new, skips existing) or 'replace' (replaces all students & attendance).
        """
        df = df.copy()
        df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
        missing = [c for c in STUDENT_COLUMNS if c not in df.columns]
        if missing:
            return False, f"Missing required columns: {', '.join(missing)}", {}

        valid_rows = []
        invalid_count = 0
        seen_ids = set()
        duplicate_in_file = 0

        for _, row in df.iterrows():
            ok, _, cleaned = self.validate_student_payload(
                row["student_id"],
                row["student_name"],
                row["year"],
                row["cgpa"],
                row["distance_from_campus"],
                row["hostel_status"],
                row["part_time_job"],
                row["extracurricular_activities"],
            )
            if not ok or cleaned is None:
                invalid_count += 1
                continue
            if cleaned["student_id"] in seen_ids:
                duplicate_in_file += 1
                continue
            seen_ids.add(cleaned["student_id"])
            valid_rows.append(cleaned)

        if not valid_rows:
            return False, "No valid student records found in the uploaded CSV.", {
                "invalid": invalid_count,
                "duplicates_in_file": duplicate_in_file,
            }

        inserted = 0
        skipped_existing = 0
        with self._connection() as conn:
            if mode == "replace":
                conn.execute("DELETE FROM attendance")
                conn.execute("DELETE FROM students")

            for r in valid_rows:
                exists = conn.execute(
                    "SELECT 1 FROM students WHERE student_id = ?", (r["student_id"],)
                ).fetchone()
                if exists:
                    skipped_existing += 1
                    continue
                conn.execute(
                    """
                    INSERT INTO students (
                        student_id, student_name, year, cgpa, distance_from_campus,
                        hostel_status, part_time_job, extracurricular_activities
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        r["student_id"],
                        r["student_name"],
                        r["year"],
                        r["cgpa"],
                        r["distance_from_campus"],
                        r["hostel_status"],
                        r["part_time_job"],
                        r["extracurricular_activities"],
                    ),
                )
                inserted += 1

        self.set_metadata("dataset_source", f"User Uploaded CSV ({datetime.now().strftime('%Y-%m-%d %H:%M')})")
        if sync_csv:
            self.sync_to_csv()
        stats = {
            "inserted": inserted,
            "skipped_existing": skipped_existing,
            "invalid": invalid_count,
            "duplicates_in_file": duplicate_in_file,
        }
        return True, f"Imported {inserted} students ({skipped_existing} existing skipped, {invalid_count} invalid).", stats

    def import_attendance_csv(
        self, df: pd.DataFrame, mode: str = "merge", sync_csv: bool = True
    ) -> Tuple[bool, str, Dict[str, int]]:
        """Import attendance records from a DataFrame."""
        df = df.copy()
        df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
        missing = [c for c in ATTENDANCE_COLUMNS if c not in df.columns]
        if missing:
            return False, f"Missing required columns: {', '.join(missing)}", {}

        existing_students = set(self.get_all_students()["student_id"].tolist())
        inserted = 0
        skipped_unknown = 0
        skipped_duplicate = 0
        invalid_rows = 0

        with self._connection() as conn:
            if mode == "replace":
                conn.execute("DELETE FROM attendance")

            for _, row in df.iterrows():
                sid = str(row["student_id"]).strip().upper()
                if sid not in existing_students:
                    skipped_unknown += 1
                    continue
                ok, _, valid_date, valid_status = self._validate_date_and_status(
                    row["date"], row["status"]
                )
                if not ok:
                    invalid_rows += 1
                    continue
                exists = conn.execute(
                    "SELECT 1 FROM attendance WHERE student_id = ? AND date = ?",
                    (sid, valid_date),
                ).fetchone()
                if exists:
                    skipped_duplicate += 1
                    continue
                conn.execute(
                    "INSERT INTO attendance (student_id, date, status) VALUES (?, ?, ?)",
                    (sid, valid_date, valid_status),
                )
                inserted += 1

        self.set_metadata("dataset_source", f"User Uploaded CSV ({datetime.now().strftime('%Y-%m-%d %H:%M')})")
        if sync_csv:
            self.sync_to_csv()
        stats = {
            "inserted": inserted,
            "skipped_duplicate": skipped_duplicate,
            "skipped_unknown_student": skipped_unknown,
            "invalid_rows": invalid_rows,
        }
        return True, f"Imported {inserted} attendance records ({skipped_duplicate} duplicates skipped).", stats
