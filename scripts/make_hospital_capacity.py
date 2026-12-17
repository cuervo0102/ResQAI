import pandas as pd
import numpy as np
from paths import DATA_DIR

rng = np.random.default_rng(42)          

df = pd.read_csv(DATA_DIR / "hospitals_osm.csv", encoding="utf-8-sig")

df["name"] = df["name"].replace({
    "Hospital Ibn Zohr": "Hôpital Ibn Zohr",
    "Hôpital charifa": "Hôpital Charifa",
})

df.insert(0, "hospital_id", [f"H{i+1}" for i in range(len(df))])

TYPE_BY_NAME = {
    "Centre Hospitalier Universitaire Mohammed VI": "large_public",
    "Hôpital Ibn Tofaïl": "large_public",
    "Hôpital Ibn Zohr": "large_public",
    "Hôpital Militaire Avicenne": "large_public",
    "Hôpital El Antaki": "regional",
    "Hôpital Charifa": "regional",
    "Hôpital Riad Al Mokha": "regional",
    "Clinique Internationale de Marrakech": "private",
    "Polyclinique du Sud": "private",
    "Polyclinique les Narcisses": "private",
    "Clinique Nakhil": "private",
    "Clinique Le Marrakech": "private",
    "Clinique Toubkal": "private",
    "Clinique Lemsalah": "private",
}
df["type"] = df["name"].map(TYPE_BY_NAME)
missing = df[df["type"].isna()]["name"].tolist()
assert not missing, f"Add these hospitals to TYPE_BY_NAME: {missing}"

size = {"large_public": 6, "regional": 4, "private": 3}
df["ambulances"] = (df["type"].map(size) - rng.integers(0, 2, size=len(df))).clip(lower=1)

beds = {"large_public": (120, 250), "regional": (60, 140), "private": (30, 90)}
df["beds_free"] = [int(rng.integers(*beds[t])) for t in df["type"]]

df["trauma_capable"] = df["type"].isin(["large_public", "regional"]) & (rng.random(len(df)) < 0.7)

df.to_csv(DATA_DIR / "hospitals.csv", index=False, encoding="utf-8-sig")
print(f"Saved {len(df)} hospitals to {DATA_DIR / 'hospitals.csv'}")
print(df[["hospital_id", "name", "type", "ambulances", "beds_free"]].to_string(index=False))