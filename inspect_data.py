
import pandas as pd

# Load our dataset
df = pd.read_csv("data/exercise_data.csv")

print("\n========== DATASET SUMMARY ==========")

print("Total samples:", len(df))
print("Total features:", len(df.columns))

print("\nSamples per exercise:")
print(df["label"].value_counts())

print("\nSeparate recordings per exercise:")
print(
    df.groupby("label")["recording_id"].nunique()
)

print("\nMissing values:", df.isnull().sum().sum())

print("\nDuplicate rows:", df.duplicated().sum())

print("\nDataset preview:")
print(df.head())

print("\n========== INSPECTION COMPLETE ==========")
