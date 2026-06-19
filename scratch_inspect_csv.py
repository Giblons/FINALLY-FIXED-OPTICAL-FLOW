import pandas as pd
import numpy as np

df = pd.read_csv("logs/chiayi_test_run_fixed.csv")
# Filter out the summary row if it exists
df = df[df['frame_index'].apply(lambda x: str(x).isdigit())]
df['frame_index'] = df['frame_index'].astype(int)
df['error_m'] = df['error_m'].astype(float)
df['map_confidence'] = df['map_confidence'].astype(float)
df['map_inliers'] = df['map_inliers'].astype(float)

print(f"Total rows: {len(df)}")
print(f"Mean error: {df['error_m'].mean():.2f} m")
print(f"Max error: {df['error_m'].max():.2f} m at frame {df.loc[df['error_m'].idxmax(), 'frame_index']}")

# Find successful map locks
locks = df[df['map_confidence'] >= 0.38]
print(f"Total map locks: {len(locks)}")
if len(locks) > 0:
    print("\nFirst 10 map locks:")
    print(locks[['frame_index', 'gt_lat', 'gt_lon', 'est_lat', 'est_lon', 'error_m', 'map_confidence', 'map_inliers']].head(10))
    print("\nLast 10 map locks:")
    print(locks[['frame_index', 'gt_lat', 'gt_lon', 'est_lat', 'est_lon', 'error_m', 'map_confidence', 'map_inliers']].tail(10))
else:
    print("No map locks found above threshold!")
