import pandas as pd
from pathlib import Path

# ROOT project
ROOT = Path(__file__).resolve().parents[2]

# PATH dengan spasi (AMAN)
CSV_PATH = ROOT / "src" / "dataset" / "dataset strava review.csv"
JSON_PATH = ROOT / "src" / "dataset" / "dataset_strava_review.json"

print("CSV PATH :", CSV_PATH)
print("JSON PATH:", JSON_PATH)

# load csv
df = pd.read_csv(CSV_PATH)

# labeling sentimen
def map_label(score):
    if score <= 2:
        return "negative"
    elif score == 3:
        return "neutral"
    else:
        return "positive"

df["label"] = df["score"].apply(map_label)

# panjang review
df["review_length"] = df["content"].astype(str).apply(lambda x: len(x.split()))

# simpan ke json (format streamlit-friendly)
df.to_json(
    JSON_PATH,
    orient="records",
    indent=2,
    force_ascii=False
)

print("✅ JSON BERHASIL DIBUAT")
print("➡️", JSON_PATH)
