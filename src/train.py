"""Step 2 - train churn models on data queried from PostgreSQL and write results back.

Flow:
  SQL query (v_customer_features) -> cleaning -> train/test split
  -> Logistic Regression and Random Forest -> metrics
  -> model_runs table (metrics + serialised model)
  -> predictions table (churn probability for every customer, best model)

Run:  python -m src.train
"""

import io
import json
import time

import joblib
import numpy as np
from psycopg2 import Binary
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src import db, features

RANDOM_STATE = 42

TRAINING_QUERY = f"""
SELECT {features.FEATURE_COLUMNS_SQL}
FROM v_customer_features
WHERE churned IS NOT NULL
ORDER BY customer_id
"""

SCORING_QUERY = f"""
SELECT {features.FEATURE_COLUMNS_SQL}
FROM v_customer_features
"""

INSERT_RUN_SQL = """
INSERT INTO model_runs (model_name, data_source, train_rows, test_rows,
                        accuracy, precision_score, recall_score, f1_score, roc_auc,
                        confusion_matrix, params, fetch_seconds, train_seconds, model_blob)
VALUES (%s, 'relational', %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s)
RETURNING run_id
"""

INSERT_PREDICTIONS_SQL = """
INSERT INTO predictions (run_id, customer_id, churn_probability, predicted_churn,
                         risk_level, in_test_set, source)
VALUES %s
"""


def build_models() -> dict:
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=5,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
    }


def evaluate(y_true, proba) -> dict:
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "report": classification_report(y_true, pred, target_names=["Stay", "Churn"], digits=4),
    }


def serialise(pipeline) -> bytes:
    buffer = io.BytesIO()
    joblib.dump(pipeline, buffer, compress=3)
    return buffer.getvalue()


def main() -> None:
    with db.connect() as conn:
        # 1. Query the data from PostgreSQL
        t0 = time.perf_counter()
        raw = db.query_df(conn, TRAINING_QUERY)
        fetch_seconds = time.perf_counter() - t0
        print(f"[1] Queried {len(raw)} labelled customers from v_customer_features in {fetch_seconds:.3f} s")

        # 2. Preprocessing
        df, stats = features.clean(raw)
        print(f"[2] Cleaning: {stats}")
        X = features.feature_frame(df)
        y = df[features.TARGET].astype(bool).astype(int).to_numpy()
        print(f"    Class balance: churn = {y.mean():.2%} ({y.sum()} of {len(y)})")

        X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
            X, y, df["customer_id"], test_size=0.20, stratify=y, random_state=RANDOM_STATE)
        print(f"    Train/test split (stratified 80/20): {len(X_train)} / {len(X_test)}")

        # 3. Train, test and store every model
        results = []
        for name, estimator in build_models().items():
            pipeline = Pipeline([("preprocess", features.build_preprocessor()), ("model", estimator)])
            t0 = time.perf_counter()
            pipeline.fit(X_train, y_train)
            train_seconds = time.perf_counter() - t0

            proba = pipeline.predict_proba(X_test)[:, 1]
            m = evaluate(y_test, proba)

            params = estimator.get_params()
            run_id = db.execute(conn, INSERT_RUN_SQL, (
                name, len(X_train), len(X_test),
                round(m["accuracy"], 4), round(m["precision"], 4), round(m["recall"], 4),
                round(m["f1"], 4), round(m["roc_auc"], 4),
                json.dumps(m["confusion"]), json.dumps(params, default=str),
                round(fetch_seconds, 4), round(train_seconds, 4),
                Binary(serialise(pipeline)),
            ), fetch_one=True)[0]

            print(f"\n[3] {name} (run_id={run_id}, trained in {train_seconds:.2f} s)")
            print(f"    accuracy={m['accuracy']:.4f} precision={m['precision']:.4f} "
                  f"recall={m['recall']:.4f} f1={m['f1']:.4f} roc_auc={m['roc_auc']:.4f}")
            print(f"    confusion matrix: {m['confusion']}")
            print("    " + m["report"].replace("\n", "\n    "))
            results.append({"name": name, "run_id": run_id, "pipeline": pipeline, **m})

        # 4. Activate the best model (highest F1)
        best = max(results, key=lambda r: r["f1"])
        db.execute(conn, "UPDATE model_runs SET is_active = false WHERE is_active")
        db.execute(conn, "UPDATE model_runs SET is_active = true WHERE run_id = %s", (best["run_id"],))
        print(f"\n[4] Active model: {best['name']} (run_id={best['run_id']}, f1={best['f1']:.4f})")

        # 5. Score every customer and write the predictions back to PostgreSQL
        all_df, _ = features.clean(db.query_df(conn, SCORING_QUERY))
        proba_all = best["pipeline"].predict_proba(features.feature_frame(all_df))[:, 1]
        test_ids = set(id_test)
        rows = [
            (best["run_id"], cid, round(float(p), 4), bool(p >= 0.5),
             features.risk_level(float(p)), cid in test_ids, "batch")
            for cid, p in zip(all_df["customer_id"], proba_all)
        ]
        db.insert_many(conn, INSERT_PREDICTIONS_SQL, rows)

        summary = db.query_df(conn, """
            SELECT risk_level, count(*) AS customers, round(avg(churn_probability), 4) AS avg_probability
            FROM predictions WHERE run_id = %s
            GROUP BY risk_level ORDER BY avg_probability
        """, (best["run_id"],))
        print(f"[5] Wrote {len(rows)} rows to the predictions table:")
        print("    " + summary.to_string(index=False).replace("\n", "\n    "))


if __name__ == "__main__":
    np.random.seed(RANDOM_STATE)
    main()
