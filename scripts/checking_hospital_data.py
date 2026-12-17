import pandas as pd
import numpy as np
from paths import DATA_DIR

rng = np.random.default_rng(42)         

df = pd.read_csv(DATA_DIR / "hospitals_osm.csv")

df.insert(0, "hospital_id", [f"H{i+1}" for i in range(len(df))])

df["type"] = rng.choice(
    ["large_public", "regional", "small_clinic", "private"],
    size=len(df), p=[0.2, 0.3, 0.3, 0.2],
)

size = {"large_public": 6, "regional": 4, "private": 3, "small_clinic": 1}
df["ambulances"] = df["type"].map(size) - rng.integers(0, 2, size=len(df))
df["ambulances"] = df["ambulances"].clip(lower=1)

beds = {"large_public": (120, 250), "regional": (60, 140),
        "private": (30, 90), "small_clinic": (10, 40)}
df["beds_free"] = [int(rng.integers(*beds[t])) for t in df["type"]]

df["trauma_capable"] = df["type"].isin(["large_public", "regional"]) & (rng.random(len(df)) < 0.7)

df.to_csv(DATA_DIR / "hospitals.csv", index=False)
print(f"Saved {len(df)} hospitals to {DATA_DIR / 'hospitals.csv'}")
print(df.to_string(index=False))