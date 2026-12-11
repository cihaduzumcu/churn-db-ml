"""Step 1 - import the Kaggle Telco Customer Churn CSV into PostgreSQL.

This is the only place the CSV file is used. Training, benchmarking and the
web app read the data from the database.

Run:  python -m src.load_data  [path/to/csv]
"""

import sys
import time
from pathlib import Path

from src import db

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

COUNT_SQL = """
SELECT (SELECT count(*) FROM customers)              AS customers,
       (SELECT count(*) FROM accounts)               AS accounts,
       (SELECT count(*) FROM services)               AS services,
       (SELECT count(*) FROM churn_labels)           AS churn_labels,
       (SELECT count(*) FROM customers_json)         AS customers_json,
       (SELECT count(*) FROM contract_types)         AS contract_types,
       (SELECT count(*) FROM payment_methods)        AS payment_methods,
       (SELECT count(*) FROM internet_service_types) AS internet_service_types,
       (SELECT count(*) FROM accounts WHERE total_charges IS NULL) AS null_total_charges
"""


def main() -> None:
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
    if not csv_path.exists():
        sys.exit(f"CSV not found: {csv_path}\nDownload it from Kaggle into the data/ folder.")

    start = time.perf_counter()
    with db.connect() as conn:
        print("[1/3] Creating schema (sql/01_schema.sql) ...")
        db.run_sql_file(conn, ROOT / "sql" / "01_schema.sql")

        print(f"[2/3] COPY {csv_path.name} -> staging_telco ...")
        db.copy_csv(conn, "staging_telco", csv_path)

        print("[3/3] Loading normalised tables and JSONB documents (sql/02_load_from_staging.sql) ...")
        db.run_sql_file(conn, ROOT / "sql" / "02_load_from_staging.sql")

        counts = db.query_df(conn, COUNT_SQL).iloc[0]

    print(f"\nDone in {time.perf_counter() - start:.2f} s. Row counts:")
    for name, value in counts.items():
        print(f"  {name:<24}{int(value):>6}")


if __name__ == "__main__":
    main()
