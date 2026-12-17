import pandas as pd
import numpy as np
from paths import DATA_DIR

rng = np.random.default_rng(43)

hospitals = pd.read_csv(DATA_DIR / "hospitals.csv")

rows = []
n = 1
for _, h in hospitals.iterrows():
    for _ in range(int(h["ambulances"])):
        rows.append({
            "ambulance_id": f"AMB-{n:03d}",
            "home_hospital_id": h["hospital_id"],
            "type": rng.choice(["basic", "advanced"], p=[0.7, 0.3]),
            "crew_size": int(rng.choice([2, 3])),
            "status": rng.choice(["available", "unavailable"], p=[0.9, 0.1]),
            "fuel_level": int(rng.integers(40, 101)),
        })
        n += 1

df = pd.DataFrame(rows)
df.to_csv(DATA_DIR / "ambulances.csv", index=False)
print(f"Saved {len(df)} ambulances")
print(df.groupby("home_hospital_id").size())