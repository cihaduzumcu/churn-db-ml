"""PostgreSQL connection helpers shared by every script and the web app."""

import os
import time
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2
from dotenv import load_dotenv
from psycopg2.extras import execute_values

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def connection_params() -> dict:
    """Read connection settings from .env (defaults match docker-compose.yml)."""
    return {
        "host": os.getenv("DB_HOST", "localhost"),
        "port": int(os.getenv("DB_PORT", "5433")),
        "dbname": os.getenv("DB_NAME", "churn_db"),
        "user": os.getenv("DB_USER", "churn_user"),
        "password": os.getenv("DB_PASSWORD", "churn_pass"),
    }


def _open(retries: int = 5, wait_seconds: float = 2.0):
    """Connect, retrying a few times while the database container is starting."""
    for attempt in range(1, retries + 1):
        try:
            return psycopg2.connect(**connection_params())
        except psycopg2.OperationalError:
            if attempt == retries:
                raise
            time.sleep(wait_seconds)


@contextmanager
def connect():
    """Open a connection; commit on success, roll back on error, always close."""
    conn = _open()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def query_df(conn, sql: str, params=None) -> pd.DataFrame:
    """Run a SELECT and return the rows as a DataFrame (NUMERIC -> float)."""
    with conn.cursor() as cur:
        cur.execute(sql, params)
        columns = [col[0] for col in cur.description]
        df = pd.DataFrame(cur.fetchall(), columns=columns)
    for col in df.columns:
        if df[col].dtype == object and df[col].map(lambda v: isinstance(v, Decimal)).any():
            df[col] = df[col].map(lambda v: float(v) if v is not None else np.nan)
    return df


def execute(conn, sql: str, params=None, fetch_one: bool = False):
    """Run INSERT/UPDATE/DDL; optionally return the first row (e.g. RETURNING id)."""
    with conn.cursor() as cur:
        cur.execute(sql, params)
        return cur.fetchone() if fetch_one else None


def insert_many(conn, sql: str, rows: list, page_size: int = 1000) -> None:
    """Bulk insert with a single multi-row INSERT per page. sql must contain 'VALUES %s'."""
    with conn.cursor() as cur:
        execute_values(cur, sql, rows, page_size=page_size)


def run_sql_file(conn, path: Path) -> None:
    """Execute every statement in a .sql file."""
    with conn.cursor() as cur:
        cur.execute(Path(path).read_text(encoding="utf-8"))


def copy_csv(conn, table: str, csv_path: Path) -> None:
    """Stream a CSV file into a table with PostgreSQL COPY."""
    with conn.cursor() as cur, open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        cur.copy_expert(f"COPY {table} FROM STDIN WITH (FORMAT csv, HEADER true)", f)
