"""Streamlit web app.

Shows the model results stored in PostgreSQL and predicts churn for a new
customer: the customer is inserted into the database, scored by the active
model (loaded from the model_runs table) and the prediction is saved back.

Run:  python -m streamlit run app/streamlit_app.py
"""

import io
import json
import sys
import uuid
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import db, features  # noqa: E402

RISK_ORDER = ["Low", "Medium", "High"]
ADDONS = {
    "online_security": "Online security",
    "online_backup": "Online backup",
    "device_protection": "Device protection",
    "tech_support": "Tech support",
    "streaming_tv": "Streaming TV",
    "streaming_movies": "Streaming movies",
}

INSERT_CUSTOMER_SQL = """
INSERT INTO customers (customer_id, gender, senior_citizen, partner, dependents)
VALUES (%(customer_id)s, %(gender)s, %(senior_citizen)s, %(partner)s, %(dependents)s)
"""
INSERT_ACCOUNT_SQL = """
INSERT INTO accounts (customer_id, tenure_months, contract_type_id, payment_method_id,
                      paperless_billing, monthly_charges, total_charges)
VALUES (%(customer_id)s, %(tenure_months)s,
        (SELECT contract_type_id  FROM contract_types  WHERE name = %(contract)s),
        (SELECT payment_method_id FROM payment_methods WHERE name = %(payment_method)s),
        %(paperless_billing)s, %(monthly_charges)s, %(total_charges)s)
"""
INSERT_SERVICES_SQL = """
INSERT INTO services (customer_id, phone_service, multiple_lines, internet_service_type_id,
                      online_security, online_backup, device_protection, tech_support,
                      streaming_tv, streaming_movies)
VALUES (%(customer_id)s, %(phone_service)s, %(multiple_lines)s,
        (SELECT internet_service_type_id FROM internet_service_types WHERE name = %(internet_service)s),
        %(online_security)s, %(online_backup)s, %(device_protection)s, %(tech_support)s,
        %(streaming_tv)s, %(streaming_movies)s)
"""
INSERT_DOCUMENT_SQL = "INSERT INTO customers_json (customer_id, doc) VALUES (%s, %s::jsonb)"
INSERT_PREDICTION_SQL = """
INSERT INTO predictions (run_id, customer_id, churn_probability, predicted_churn,
                         risk_level, in_test_set, source)
VALUES (%s, %s, %s, %s, %s, false, 'app')
"""

st.set_page_config(page_title="Customer Churn | PostgreSQL + ML", page_icon="📉", layout="wide")


# ----------------------------------------------------------------------------
# Database helpers
# ----------------------------------------------------------------------------
def read(sql: str, params=None) -> pd.DataFrame:
    with db.connect() as conn:
        return db.query_df(conn, sql, params)


def active_run():
    df = read("""
        SELECT run_id, model_name, trained_at, accuracy, precision_score, recall_score,
               f1_score, roc_auc, confusion_matrix
        FROM model_runs WHERE is_active
    """)
    return None if df.empty else df.iloc[0]


@st.cache_resource
def load_model(run_id: int):
    """Load the serialised scikit-learn pipeline stored in model_runs.model_blob."""
    with db.connect() as conn:
        blob = db.execute(conn, "SELECT model_blob FROM model_runs WHERE run_id = %s",
                          (run_id,), fetch_one=True)[0]
    return joblib.load(io.BytesIO(bytes(blob)))


def to_document(c: dict) -> dict:
    """Same nested document layout as sql/02_load_from_staging.sql."""
    return {
        "customer_id": c["customer_id"],
        "demographics": {k: c[k] for k in ("gender", "senior_citizen", "partner", "dependents")},
        "account": {k: c[k] for k in ("tenure_months", "contract", "payment_method",
                                      "paperless_billing", "monthly_charges", "total_charges")},
        "services": {
            "phone": {k: c[k] for k in ("phone_service", "multiple_lines")},
            "internet": {"type": c["internet_service"], **{k: c[k] for k in ADDONS}},
        },
        "churn": None,
    }


# ----------------------------------------------------------------------------
# Layout
# ----------------------------------------------------------------------------
st.sidebar.title("Customer Churn")
st.sidebar.caption("PostgreSQL ⇄ scikit-learn")
page = st.sidebar.radio("Page", ["Overview", "Risk list", "New customer", "Data structure benchmark"])

run = active_run()
if run is None:
    st.warning("No trained model found. Run `python -m src.train` first.")
    st.stop()
run_id = int(run["run_id"])
st.sidebar.markdown(f"**Active model:** {run['model_name']}  \nrun_id = {run_id}")

# ----------------------------------------------------------------------------
if page == "Overview":
    st.title("Customer churn prediction")

    kpi = read("""
        SELECT (SELECT count(*) FROM customers)             AS customers,
               (SELECT avg(churned::int) FROM churn_labels) AS churn_rate,
               (SELECT count(*) FROM predictions
                 WHERE run_id = %s AND risk_level = 'High')  AS high_risk
    """, (run_id,)).iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{int(kpi['customers']):,}")
    c2.metric("Actual churn rate", f"{kpi['churn_rate']:.1%}")
    c3.metric("High-risk customers", f"{int(kpi['high_risk']):,}")
    c4.metric(f"F1-score ({run['model_name']})", f"{run['f1_score']:.3f}")

    st.subheader("Model comparison (test set)")
    runs = read("""
        SELECT run_id, model_name, trained_at, train_rows, test_rows,
               accuracy, precision_score AS precision, recall_score AS recall,
               f1_score AS f1, roc_auc, train_seconds, is_active
        FROM model_runs ORDER BY run_id DESC
    """)
    st.dataframe(runs, hide_index=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Confusion matrix (active model)")
        cm = run["confusion_matrix"]
        st.dataframe(pd.DataFrame(
            [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
            index=["Actual: stay", "Actual: churn"],
            columns=["Predicted: stay", "Predicted: churn"],
        ))
    with right:
        st.subheader("Customers per risk level")
        dist = read("""
            SELECT p.risk_level, count(*) AS customers,
                   avg(p.churn_probability) AS avg_probability,
                   avg(cl.churned::int)     AS actual_churn_rate
            FROM predictions p
            LEFT JOIN churn_labels cl USING (customer_id)
            WHERE p.run_id = %s
            GROUP BY p.risk_level
        """, (run_id,))
        st.altair_chart(
            alt.Chart(dist).mark_bar().encode(
                x=alt.X("risk_level:N", sort=RISK_ORDER, title="Risk level"),
                y=alt.Y("customers:Q", title="Customers"),
                color=alt.Color("risk_level:N", sort=RISK_ORDER, legend=None,
                                scale=alt.Scale(domain=RISK_ORDER,
                                                range=["#4c9f70", "#e0a030", "#d0453b"])),
                tooltip=["risk_level", "customers", "avg_probability", "actual_churn_rate"],
            )
        )
        dist["risk_level"] = pd.Categorical(dist["risk_level"], RISK_ORDER, ordered=True)
        st.dataframe(dist.sort_values("risk_level"), hide_index=True)

# ----------------------------------------------------------------------------
elif page == "Risk list":
    st.title("Churn risk per customer")
    st.caption("Predictions read from the predictions table (active model).")

    df = read("""
        SELECT p.customer_id, v.contract, v.tenure_months, v.monthly_charges,
               v.internet_service, v.payment_method,
               p.churn_probability, p.risk_level, p.predicted_churn,
               v.churned AS actual_churn, p.in_test_set, p.source, p.predicted_at
        FROM predictions p
        JOIN v_customer_features v USING (customer_id)
        WHERE p.run_id = %s
        ORDER BY p.churn_probability DESC
    """, (run_id,))

    contracts = sorted(df["contract"].unique())
    c1, c2, c3 = st.columns(3)
    risk = c1.multiselect("Risk level", RISK_ORDER[::-1], default=["High"])
    chosen_contracts = c2.multiselect("Contract", contracts, default=contracts)
    test_only = c3.checkbox("Only test-set customers")

    view = df[df["risk_level"].isin(risk) & df["contract"].isin(chosen_contracts)]
    if test_only:
        view = view[view["in_test_set"]]
    st.caption(f"{len(view):,} customers")
    st.dataframe(
        view, hide_index=True,
        column_config={
            "churn_probability": st.column_config.ProgressColumn(
                "churn_probability", min_value=0.0, max_value=1.0, format="%.2f"),
        },
    )

# ----------------------------------------------------------------------------
elif page == "New customer":
    st.title("Predict churn for a new customer")
    st.caption("Save and predict: INSERT into customers, accounts, services and customers_json → "
               "score with the active model → INSERT into predictions.")

    contracts = read("SELECT name FROM contract_types ORDER BY contract_type_id")["name"].tolist()
    payments = read("SELECT name FROM payment_methods ORDER BY payment_method_id")["name"].tolist()
    internet_types = read("SELECT name FROM internet_service_types ORDER BY internet_service_type_id")["name"].tolist()

    with st.form("new_customer"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Demographics**")
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.checkbox("Senior citizen")
            partner = st.checkbox("Has partner")
            dependents = st.checkbox("Has dependents")
        with c2:
            st.markdown("**Account**")
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=2, step=1)
            contract = st.selectbox("Contract", contracts)
            payment = st.selectbox("Payment method", payments)
            paperless = st.checkbox("Paperless billing", value=True)
            monthly = st.number_input("Monthly charges", min_value=0.0, max_value=500.0, value=80.0, step=0.5)
        with c3:
            st.markdown("**Services**")
            phone = st.checkbox("Phone service", value=True)
            multiple = st.checkbox("Multiple lines")
            internet = st.selectbox("Internet service", internet_types)
            addons = {col: st.checkbox(label) for col, label in ADDONS.items()}
        submitted = st.form_submit_button("Save and predict", type="primary")

    if submitted:
        customer_id = "NEW-" + uuid.uuid4().hex[:8].upper()
        no_internet = internet == "No"
        customer = {
            "customer_id": customer_id,
            "gender": gender,
            "senior_citizen": bool(senior),
            "partner": bool(partner),
            "dependents": bool(dependents),
            "tenure_months": int(tenure),
            "contract": contract,
            "payment_method": payment,
            "paperless_billing": bool(paperless),
            "monthly_charges": float(monthly),
            "total_charges": round(float(tenure) * float(monthly), 2),
            "phone_service": bool(phone),
            "multiple_lines": ("Yes" if multiple else "No") if phone else "No phone service",
            "internet_service": internet,
            **{col: "No internet service" if no_internet else ("Yes" if on else "No")
               for col, on in addons.items()},
        }

        model = load_model(run_id)
        X = features.feature_frame(features.clean(pd.DataFrame([customer]))[0])
        probability = float(model.predict_proba(X)[0, 1])
        level = features.risk_level(probability)

        with db.connect() as conn:   # one transaction
            db.execute(conn, INSERT_CUSTOMER_SQL, customer)
            db.execute(conn, INSERT_ACCOUNT_SQL, customer)
            db.execute(conn, INSERT_SERVICES_SQL, customer)
            db.execute(conn, INSERT_DOCUMENT_SQL, (customer_id, json.dumps(to_document(customer))))
            db.execute(conn, INSERT_PREDICTION_SQL,
                       (run_id, customer_id, round(probability, 4), probability >= 0.5, level))

        st.success(f"Customer {customer_id} and its prediction were saved to PostgreSQL.")
        r1, r2, r3 = st.columns(3)
        r1.metric("Churn probability", f"{probability:.1%}")
        r2.metric("Risk level", level)
        r3.metric("Prediction", "Churn" if probability >= 0.5 else "Stay")

    st.subheader("Predictions made in this app")
    st.dataframe(read("""
        SELECT p.predicted_at, p.customer_id, v.contract, v.tenure_months, v.monthly_charges,
               v.internet_service, p.churn_probability, p.risk_level, p.predicted_churn
        FROM predictions p
        JOIN v_customer_features v USING (customer_id)
        WHERE p.source = 'app'
        ORDER BY p.predicted_at DESC
        LIMIT 20
    """), hide_index=True)

# ----------------------------------------------------------------------------
else:
    st.title("Relational tables vs JSONB documents")
    st.caption("Latest results of python -m src.benchmark (benchmark_results table).")

    bench = read("""
        SELECT DISTINCT ON (structure, test_name, metric)
               structure, test_name, metric, value, unit, repetitions, measured_at
        FROM benchmark_results
        ORDER BY structure, test_name, metric, measured_at DESC
    """)
    if bench.empty:
        st.info("No benchmark results yet. Run `python -m src.benchmark`.")
        st.stop()

    table = (bench.pivot_table(index=["test_name", "metric", "unit"], columns="structure", values="value")
                  .reset_index())
    st.dataframe(table, hide_index=True)

    times = bench[bench["metric"] == "avg_time"]
    st.subheader("Average query time (ms)")
    st.altair_chart(
        alt.Chart(times).mark_bar().encode(
            y=alt.Y("test_name:N", title=None, axis=alt.Axis(labelLimit=320)),
            yOffset=alt.YOffset("structure:N"),
            x=alt.X("value:Q", title="Average time (ms)"),
            color=alt.Color("structure:N", title="Structure"),
            tooltip=["test_name", "structure", "value"],
        ).properties(height=260)
    )
