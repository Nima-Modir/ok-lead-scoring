import logging
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from lead_scoring import config, db

log = logging.getLogger(__name__)


def load_csv_to_postgres(csv_path: Path = config.LEADS_CSV) -> int:
    engine = db.get_engine()
    db.run_sql_file(engine, "schema.sql")

    df = pd.read_csv(csv_path)
    missing_cols = set(config.COLUMN_MAP) - set(df.columns)
    if missing_cols:
        raise ValueError(f"CSV is missing expected columns: {missing_cols}")

    df = df.rename(columns=config.COLUMN_MAP)[list(config.COLUMN_MAP.values())]
    df["created_at"] = pd.to_datetime(df["created_at"])

    with engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE raw_leads RESTART IDENTITY"))
        df.to_sql("raw_leads", conn, if_exists="append", index=False, method="multi", chunksize=5000)

    count = db.read_sql(engine, "SELECT COUNT(*) AS n FROM raw_leads")["n"].iloc[0]
    log.info("Loaded %d rows from %s into raw_leads", count, csv_path.name)
    return int(count)
