import pandas as pd

KEY = ["phase", "model", "dataset", "protocol"]


def append_results(rows, path):
    """Add rows to the single results table. A rerun replaces the old row with the same key."""
    new = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_csv(path)
        merged = old.merge(new[KEY].drop_duplicates(), on=KEY, how="left", indicator=True)
        old = old[merged["_merge"].to_numpy() == "left_only"]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    return new
