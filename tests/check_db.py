import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from map_database.pkl_store import PklTileStore

store = PklTileStore("databases/google_z18.pkl")
store.load()
print(f"Loaded {len(store._tiles)} tiles.")
meta = store.metadata
print(f"Zoom level: {meta.get('zoom_level')}")
print(f"BBox: {meta.get('bbox')}")

# Print first 20 tiles
tiles = list(store._tiles.keys())
print("First 20 tiles in DB:")
for t in tiles[:20]:
    print(t)
