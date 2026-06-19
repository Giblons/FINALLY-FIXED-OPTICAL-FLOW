import re

html_path = "logs/flight_20260616_143848.html"
with open(html_path, "r") as f:
    content = f.read()

print(f"File size: {len(content)/1024/1024:.2f} MB")

# Check for leaflet script
scripts = re.findall(r'<script src="([^"]+)"></script>', content)
print("\nLoaded JS scripts:")
for s in scripts:
    print(f" - {s}")

# Check for Leaflet map creation
map_creation = re.search(r'var map_[a-f0-9]+ = L\.map\([^)]*\);', content)
if map_creation:
    print(f"\nMap creation script found: {map_creation.group(0)}")
else:
    print("\nMap creation script NOT found!")

# Check total Polylines
polylines = re.findall(r'L\.polyline', content)
print(f"Total L.polyline instances: {len(polylines)}")

# Check total CircleMarkers
circlemarkers = re.findall(r'L\.circleMarker', content)
print(f"Total L.circleMarker instances: {len(circlemarkers)}")

# Check for any JavaScript Syntax Errors or unescaped characters
# Such as single quotes inside popup HTML
# Let's search for unbalanced single/double quotes or unescaped newlines in script strings
print("\nScanning for unescaped newlines in JS strings...")
script_blocks = re.findall(r'<script>(.*?)</script>', content, re.DOTALL)
has_newlines_in_strings = False
for sb in script_blocks:
    # Look for patterns like: popup_xxxx.setContent("...")
    # where the string contains unescaped newlines
    matches = re.findall(r'\.setContent\(["\'](.*?)(?<!\\)["\']\)', sb, re.DOTALL)
    for m in matches:
        if '\n' in m:
            print(f"⚠️ Unescaped newline in setContent: {m[:100]}...")
            has_newlines_in_strings = True
            
if not has_newlines_in_strings:
    print("No unescaped newlines found in setContent strings.")
