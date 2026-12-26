import logging

import pandas as pd
from sqlalchemy.engine import Engine

from lead_scoring import config, db

log = logging.getLogger(__name__)


def fetch_leads(engine: Engine, since: str | None = None) -> pd.DataFrame:
    query = "SELECT * FROM raw_leads"
    params = {}
    if since:
        query += " WHERE created_at >= :since"
        params["since"] = since
    df = db.read_sql(engine, query, params)
    return df.drop(columns=["id", "loaded_at"])


def clean_leads(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["created_at"] = pd.to_datetime(df["created_at"])
    before = len(df)
    # some leads are duplicated a few minutes apart, keep the first one
    df = df.sort_values("created_at").drop_duplicates("lead_id", keep="first").reset_index(drop=True)
    if before != len(df):
        log.info("Removed %d duplicated lead records (%d -> %d rows)", before - len(df), before, len(df))
    return df


def load_clean_leads(since: str | None = None) -> pd.DataFrame:
    engine = db.get_engine()
    return clean_leads(fetch_leads(engine, since))


def time_split(df: pd.DataFrame, test_start: str = config.TEST_START):
    dev = df[df["created_at"] < test_start].reset_index(drop=True)
    test = df[df["created_at"] >= test_start].reset_index(drop=True)
    return dev, test
