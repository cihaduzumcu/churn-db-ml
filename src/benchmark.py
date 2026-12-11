"""Step 3 - compare the relational tables with the JSONB document structure.

Measures, for both structures:
  * query time of the full feature set used by the model (6-table JOIN vs JSONB extraction)
  * query time of a filtered query (indexes)
  * query time of an aggregation (churn rate per contract type)
  * end-to-end model pipeline: fetch + preprocessing + training time and F1-score
  * storage size (tables + indexes)
Results are printed and saved to the benchmark_results table.

Run:  python -m src.benchmark
"""

import statistics
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src import db, features

REPETITIONS = 30
WARMUP = 3
RANDOM_STATE = 42

QUERIES = {
    "full feature fetch": {
        "relational": f"SELECT {features.FEATURE_COLUMNS_SQL} FROM v_customer_features WHERE churned IS NOT NULL",
        "jsonb": f"SELECT {features.FEATURE_COLUMNS_SQL} FROM v_customer_features_json WHERE churned IS NOT NULL",
    },
    "filtered query": {
        "relational": """
            SELECT count(*)
            FROM accounts a
            JOIN contract_types ct ON ct.contract_type_id = a.contract_type_id
            WHERE ct.name = 'Month-to-month' AND a.monthly_charges > 70""",
        "jsonb": """
            SELECT count(*)
            FROM customers_json
            WHERE doc @> '{"account": {"contract": "Month-to-month"}}'
              AND (doc #>> '{account,monthly_charges}')::numeric > 70""",
    },
    "aggregation (churn rate by contract)": {
        "relational": """
            SELECT ct.name AS contract, avg(cl.churned::int) AS churn_rate
            FROM accounts a
            JOIN contract_types ct ON ct.contract_type_id = a.contract_type_id
            JOIN churn_labels cl ON cl.customer_id = a.customer_id
            GROUP BY ct.name""",
        "jsonb": """
            SELECT doc #>> '{account,contract}' AS contract,
                   avg((doc ->> 'churn')::boolean::int) AS churn_rate
            FROM customers_json
            WHERE doc ->> 'churn' IS NOT NULL
            GROUP BY 1""",
    },
}

STORAGE_SQL = {
    "relational": """
        SELECT sum(pg_total_relation_size(t))::bigint
        FROM unnest(ARRAY['customers', 'accounts', 'services', 'churn_labels', 'contract_types',
                          'payment_methods', 'internet_service_types']::regclass[]) AS t""",
    "jsonb": "SELECT pg_total_relation_size('customers_json')::bigint",
}

INSERT_SQL = """
INSERT INTO benchmark_results (structure, test_name, metric, value, unit, repetitions)
VALUES %s
"""


def time_query(conn, sql: str) -> list[float]:
    """Run a query WARMUP + REPETITIONS times; return the timings (ms) of the measured runs."""
    timings = []
    with conn.cursor() as cur:
        for i in range(WARMUP + REPETITIONS):
            t0 = time.perf_counter()
            cur.execute(sql)
            cur.fetchall()
            elapsed = (time.perf_counter() - t0) * 1000
            if i >= WARMUP:
                timings.append(elapsed)
    return timings


def model_pipeline(conn, structure: str) -> dict:
    """Fetch -> clean -> train Logistic Regression -> F1, timing every stage."""
    t0 = time.perf_counter()
    raw = db.query_df(conn, QUERIES["full feature fetch"][structure])
    t1 = time.perf_counter()
    df, _ = features.clean(raw)
    df = df.sort_values("customer_id").reset_index(drop=True)   # identical row order for both sources
    X = features.feature_frame(df)
    y = df[features.TARGET].astype(bool).astype(int).to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    t2 = time.perf_counter()
    model = Pipeline([
        ("preprocess", features.build_preprocessor()),
        ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
    ]).fit(X_train, y_train)
    t3 = time.perf_counter()
    f1 = f1_score(y_test, model.predict(X_test))
    return {
        "fetch_ms": (t1 - t0) * 1000,
        "preprocess_ms": (t2 - t1) * 1000,
        "train_ms": (t3 - t2) * 1000,
        "f1_score": float(f1),
    }


def main() -> None:
    rows = []
    with db.connect() as conn:
        print(f"Query timings ({REPETITIONS} runs each after {WARMUP} warm-up runs)\n")
        print(f"{'test':<40}{'structure':<12}{'avg ms':>10}{'median ms':>12}{'min ms':>10}")
        for test_name, variants in QUERIES.items():
            for structure, sql in variants.items():
                t = time_query(conn, sql)
                avg, med, low = statistics.mean(t), statistics.median(t), min(t)
                print(f"{test_name:<40}{structure:<12}{avg:>10.2f}{med:>12.2f}{low:>10.2f}")
                rows += [
                    (structure, test_name, "avg_time", round(avg, 4), "ms", REPETITIONS),
                    (structure, test_name, "median_time", round(med, 4), "ms", REPETITIONS),
                ]

        print("\nModel pipeline (Logistic Regression, same split for both structures)\n")
        print(f"{'structure':<12}{'fetch ms':>10}{'prep ms':>10}{'train ms':>10}{'F1':>8}")
        for structure in ("relational", "jsonb"):
            runs = [model_pipeline(conn, structure) for _ in range(5)]
            res = {k: float(np.median([r[k] for r in runs])) for k in runs[0]}
            print(f"{structure:<12}{res['fetch_ms']:>10.2f}{res['preprocess_ms']:>10.2f}"
                  f"{res['train_ms']:>10.2f}{res['f1_score']:>8.4f}")
            for metric in ("fetch_ms", "preprocess_ms", "train_ms"):
                rows.append((structure, "model pipeline", metric.replace("_ms", "_time"),
                             round(res[metric], 4), "ms", 5))
            rows.append((structure, "model pipeline", "f1_score", round(res["f1_score"], 4), "score", 5))

        print("\nStorage size (tables + indexes)\n")
        for structure, sql in STORAGE_SQL.items():
            size_kb = db.execute(conn, sql, fetch_one=True)[0] / 1024
            print(f"{structure:<12}{size_kb:>10.1f} KB")
            rows.append((structure, "storage size", "total_size", round(size_kb, 1), "KB", 1))

        db.insert_many(conn, INSERT_SQL, rows)
    print(f"\nSaved {len(rows)} rows to benchmark_results.")


if __name__ == "__main__":
    main()
