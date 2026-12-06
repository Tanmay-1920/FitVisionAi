
import sqlite3
from pathlib import Path
from datetime import datetime


BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"

DATA_DIR.mkdir(exist_ok=True)

DB_PATH = DATA_DIR / "workouts.db"


# Create database table
def initialize_database():

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS workouts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                workout_date TEXT NOT NULL,
                duration_seconds INTEGER NOT NULL,
                curl_reps INTEGER NOT NULL,
                squat_reps INTEGER NOT NULL,
                press_reps INTEGER NOT NULL
            )
        """)


# Save a completed workout
def save_workout(duration, curls, squats, presses):

    if curls + squats + presses == 0:
        return False

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("""
            INSERT INTO workouts (
                workout_date,
                duration_seconds,
                curl_reps,
                squat_reps,
                press_reps
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            datetime.now().isoformat(
                timespec="seconds"
            ),
            int(duration),
            int(curls),
            int(squats),
            int(presses)
        ))

    return True


# Retrieve workout history
def get_workouts():

    with sqlite3.connect(DB_PATH) as conn:

        conn.row_factory = sqlite3.Row

        rows = conn.execute("""
            SELECT * FROM workouts
            ORDER BY id DESC
        """).fetchall()

    return [dict(row) for row in rows]


# Calculate overall statistics
def get_summary():

    with sqlite3.connect(DB_PATH) as conn:

        conn.row_factory = sqlite3.Row

        result = conn.execute("""
            SELECT
                COUNT(*) AS total_workouts,
                COALESCE(SUM(duration_seconds), 0)
                    AS total_duration,
                COALESCE(SUM(curl_reps), 0)
                    AS total_curls,
                COALESCE(SUM(squat_reps), 0)
                    AS total_squats,
                COALESCE(SUM(press_reps), 0)
                    AS total_presses
            FROM workouts
        """).fetchone()

    return dict(result)


if __name__ == "__main__":

    initialize_database()

    print("Database initialized successfully!")
    print("Database location:", DB_PATH)
    print("Workout summary:", get_summary())
