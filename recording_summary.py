
import pandas as pd

df = pd.read_csv("data/exercise_data.csv")

summary = (
    df.groupby(["label", "recording_id"])
    .agg(
        samples=("timestamp", "count"),
        first_frame=("timestamp", "min"),
        last_frame=("timestamp", "max")
    )
    .reset_index()
)

print("\nRECORDING SUMMARY")
print(summary.to_string(index=False))

print("\nTOTAL RECORDINGS PER CLASS")
print(df.groupby("label")["recording_id"].nunique())
