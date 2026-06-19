import sqlite3
import mercantile

lat = 23.4506388
lon = 120.2861111
zoom = 18

tile = mercantile.tile(lon, lat, zoom)
print(f"Target tile: Z={zoom}, X={tile.x}, Y={tile.y}")

# Convert to TMS Y
tms_y = (2**zoom - 1) - tile.y
print(f"TMS Y (for MBTiles): {tms_y}")

conn = sqlite3.connect('databases/chiayi.mbtiles')
cursor = conn.cursor()

cursor.execute("SELECT count(*) FROM tiles WHERE zoom_level=? AND tile_column=? AND tile_row=?", (zoom, tile.x, tms_y))
count = cursor.fetchone()[0]

if count > 0:
    print(f"SUCCESS: Tile DOES exist in chiayi.mbtiles!")
else:
    print(f"FAILED: Tile DOES NOT exist in chiayi.mbtiles!")

conn.close()
