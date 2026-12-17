from pathlib import Path
import osmnx as ox

PLACE = "Marrakech, Morocco"

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

gdf = ox.features_from_place(PLACE, tags={"amenity": "hospital"})

gdf = gdf.to_crs(epsg=32629)
gdf["geometry"] = gdf.geometry.centroid
gdf = gdf.to_crs(epsg=4326)

gdf["lat"] = gdf.geometry.y.round(5)
gdf["lon"] = gdf.geometry.x.round(5)
gdf["name"] = gdf["name"].fillna("Unnamed hospital")

out = gdf[["name", "lat", "lon"]].drop_duplicates().reset_index(drop=True)

out_path = DATA_DIR / "hospitals_osm.csv"
out.to_csv(out_path, index=False)
print(f"Saved {len(out)} hospitals to {out_path}\n")

for _, r in out.iterrows():
    print(f"{r['name']}, {r['lat']}, {r['lon']}")