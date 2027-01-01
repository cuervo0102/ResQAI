"""Downloads the named places of Marrakech from OpenStreetMap into data/landmarks.csv (ODbL)."""
import csv
import time

import osmnx as ox
from paths import DATA_DIR

CENTER, RADIUS_M = (31.6295, -7.9811), 6000          # the same area as the road network
SERVERS = ["https://overpass-api.de/api", "https://overpass.kumi.systems/api"]
KIND = {"school": "school", "kindergarten": "school", "college": "school", "language_school": "school",
        "university": "university", "place_of_worship": "mosque", "bus_station": "station", "marketplace": "market",
        "pharmacy": "pharmacy", "bank": "bank", "police": "police", "post_office": "post", "cinema": "cinema",
        "theatre": "cinema", "library": "library", "cafe": "food", "restaurant": "food", "station": "station",
        "supermarket": "market", "mall": "market", "hotel": "hotel", "guest_house": "hotel", "museum": "museum",
        "park": "park", "garden": "park", "stadium": "stadium", "sports_centre": "stadium"}
TAGS = {"amenity": [k for k in KIND if k not in ("station", "supermarket", "mall", "hotel", "guest_house", "museum", "park",
                                                 "garden", "stadium", "sports_centre")]
        + ["fire_station", "townhall", "courthouse", "community_centre", "arts_centre", "fuel"],
        "shop": ["supermarket", "mall"], "tourism": ["hotel", "guest_house", "museum", "attraction"],
        "leisure": ["park", "garden", "stadium", "sports_centre"], "railway": ["station"], "historic": True,
        "place": ["square"], "aeroway": ["aerodrome", "terminal"]}
ox.settings.use_cache, ox.settings.requests_timeout = False, 180

for attempt in range(4):
    ox.settings.overpass_url = SERVERS[attempt % 2]
    try:
        gdf = ox.features_from_point(CENTER, TAGS, dist=RADIUS_M)
        break
    except Exception as e:
        print(f"{ox.settings.overpass_url}: {type(e).__name__}: {str(e)[:120]}")
        time.sleep(15)
else:
    raise SystemExit("All attempts failed, data/landmarks.csv was not changed.")

points = gdf.geometry.representative_point()
rows = set()
for (_, r), p in zip(gdf.iterrows(), points):
    def tag(key):
        v = r.get(key)
        return " ".join(v.split()) if isinstance(v, str) else ""
    name = tag("name") or tag("name:fr") or tag("name:ar")
    if name:
        kind = next((KIND[tag(k)] for k in ("amenity", "shop", "tourism", "leisure", "railway") if tag(k) in KIND), "place")
        rows.add((name, tag("name:fr"), tag("name:en"), tag("name:ar"), kind, round(p.y, 5), round(p.x, 5)))
with open(DATA_DIR / "landmarks.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["name", "name_fr", "name_en", "name_ar", "kind", "lat", "lon"])
    w.writerows(sorted(rows))
print(f"Saved {len(rows)} places")
