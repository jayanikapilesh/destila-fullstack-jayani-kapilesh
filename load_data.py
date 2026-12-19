import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
DB_PATH = ROOT / "factory.db"


def load_all(db_path=DB_PATH):
    files = sorted(DATA_DIR.glob("tables/*.csv")) + sorted(DATA_DIR.glob("bonus/*.csv"))
    with sqlite3.connect(db_path) as conn:
        for f in files:
            df = pd.read_csv(f, dtype=str, keep_default_na=False)
            df.to_sql(f.stem, conn, if_exists="replace", index=False)
            print(f"{f.stem:25} {len(df):>6} rows")


if __name__ == "__main__":
    load_all()
    print(f"\nSaved to {DB_PATH.name}")