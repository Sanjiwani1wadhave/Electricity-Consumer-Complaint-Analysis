
from pathlib import Path
import pandas as pd

RAW_DIR = Path("raw_files")
OUTPUT_FILE = Path("dockets_combined_clean.csv")

personal_columns = [
    "CONSUMER_NAME", "CONTACT", "PHONE", "ADDRESS"
]

files = list(RAW_DIR.glob("*.csv"))

frames = []

for file in files:
    df = pd.read_csv(file)
    df.columns = df.columns.str.strip().str.upper()
    df = df.drop(columns=personal_columns, errors="ignore")
    frames.append(df)

combined = pd.concat(frames, ignore_index=True)
combined.to_csv(OUTPUT_FILE, index=False)

print("Pipeline completed successfully!")
print("Files processed:", len(files))
print("Total records:", len(combined))
