
import pandas as pd

from database import (
    initialize_database,
    get_workouts,
    get_summary
)

initialize_database()

workouts = get_workouts()
summary = get_summary()

print("\n========== FITVISION AI ==========")
print("          WORKOUT HISTORY")

print("\nTotal workouts:", summary["total_workouts"])

print(
    "Total workout time:",
    round(summary["total_duration"] / 60, 2),
    "minutes"
)

print("Total curl arm reps:", summary["total_curls"])
print("Total squats:", summary["total_squats"])
print("Total press arm reps:", summary["total_presses"])

if workouts:

    df = pd.DataFrame(workouts)

    print("\n========== SAVED WORKOUTS ==========")
    print(df.to_string(index=False))

else:

    print("\nNo workouts saved yet.")

print("\n====================================")
