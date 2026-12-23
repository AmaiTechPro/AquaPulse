import glob
import os
import pandas as pd

files = sorted(glob.glob("*.csv"))
print(f"Found {len(files)} CSV files:\n")

for f in files:
    df = pd.read_csv(f, nrows=5)
    with open(f, "r", encoding="utf-8", errors="ignore") as fp:
        n_rows = sum(1 for _ in fp) - 1
    size_mb = os.path.getsize(f) / (1024 * 1024)
    print(f"• {f} | {n_rows:,} rows | {size_mb:.1f} MB")
    print(f"  Columns: {list(df.columns)}\n")
