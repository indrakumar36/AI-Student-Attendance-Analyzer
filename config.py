"""Central configuration and constants for AI Student Attendance Analyzer."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
STUDENTS_CSV = DATA_DIR / "students.csv"
ATTENDANCE_CSV = DATA_DIR / "attendance.csv"

DATABASE_DIR = BASE_DIR / "database"
DB_PATH = DATABASE_DIR / "attendance.db"

MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "attendance_model.pkl"

OUTPUTS_DIR = BASE_DIR / "outputs"
CHARTS_DIR = OUTPUTS_DIR / "charts"
REPORTS_DIR = OUTPUTS_DIR / "reports"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"
DOCS_DIR = BASE_DIR / "docs"

# Internship & Project Metadata
INTERNSHIP_INFO = {
    "company": "Data Alcott Systems",
    "internship": "Free Online AI & Data Science Internship",
    "project_name": "AI Student Attendance Analyzer",
    "task_id": "AI-LT-009",
    "student_code": "DAS015038",
    "domain": "Learning & Training Platforms ML Analytics",
    "internship_type": "Remote",
}

# Reproducibility & Dataset Generation Defaults
RANDOM_SEED = 42
DEFAULT_NUM_STUDENTS = 320
DEFAULT_NUM_DAYS = 90

# Attendance Category Thresholds
EXCELLENT_MIN = 90.0
GOOD_MIN = 75.0
AVERAGE_MIN = 60.0

CATEGORY_ORDER = ["Excellent", "Good", "Average", "Critical"]
YEAR_OPTIONS = [1, 2, 3, 4]
YEAR_LABELS = {1: "1st Year", 2: "2nd Year", 3: "3rd Year", 4: "4th Year"}

# Enterprise Color Palette
CATEGORY_COLORS = {
    "Excellent": "#10B981",  # Emerald
    "Good": "#3B82F6",       # Royal Blue
    "Average": "#F59E0B",    # Amber
    "Critical": "#EF4444",   # Coral Red
}

STATUS_COLORS = {
    "Present": "#10B981",
    "Absent": "#EF4444",
}

# Machine Learning Temporal Split Configuration (No Data Leakage)
OBSERVATION_RATIO = 0.67  # First ~60 of 90 days for historical features; remaining ~30 days for future target
TEST_SIZE = 0.20

STUDENT_COLUMNS = [
    "student_id",
    "student_name",
    "year",
    "cgpa",
    "distance_from_campus",
    "hostel_status",
    "part_time_job",
    "extracurricular_activities",
]

ATTENDANCE_COLUMNS = [
    "student_id",
    "date",
    "status",
]


def ensure_directories() -> None:
    """Create required workspace directories if they do not exist."""
    for directory in (
        DATA_DIR,
        DATABASE_DIR,
        MODELS_DIR,
        OUTPUTS_DIR,
        CHARTS_DIR,
        REPORTS_DIR,
        SCREENSHOTS_DIR,
        DOCS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
