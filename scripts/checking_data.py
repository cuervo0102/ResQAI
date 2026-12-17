import pandas as pd
from paths import DATA_DIR

df = pd.read_csv(DATA_DIR / "hospitals_osm.csv", encoding="utf-8")

for name in df["name"]:
    has_arabic = any("\u0600" <= c <= "\u06FF" for c in name)
    garbled = "Ã" in name or "Ø" in name or "�" in name
    print(f"arabic={has_arabic!s:5} garbled={garbled!s:5} {name!r}")