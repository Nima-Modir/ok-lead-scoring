import logging
import time

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError

from lead_scoring import config

log = logging.getLogger(__name__)


def get_engine(retries: int = 10, wait_seconds: int = 3) -> Engine:
    # db container may still be starting
    engine = create_engine(config.DATABASE_URL, pool_pre_ping=True)
    for attempt in range(1, retries + 1):
        try:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return engine
        except OperationalError:
            log.warning("Database not ready (attempt %d/%d), retrying in %ds", attempt, retries, wait_seconds)
            time.sleep(wait_seconds)
    raise RuntimeError(f"Could not connect to the database at {engine.url.render_as_string(hide_password=True)}")


def run_sql_file(engine: Engine, filename: str) -> None:
    sql = (config.SQL_DIR / filename).read_text(encoding="utf-8")
    with engine.begin() as conn:
        conn.exec_driver_sql(sql)


def read_sql(engine: Engine, query: str, params: dict | None = None) -> pd.DataFrame:
    with engine.connect() as conn:
        return pd.read_sql(text(query), conn, params=params)
