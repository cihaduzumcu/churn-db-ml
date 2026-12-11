# Customer Churn Prediction — PostgreSQL + Machine Learning Integration

Author: **Cihad Ahmed Üzümcü**

A classification application that predicts which telecom customers are likely to cancel their
subscription (churn). The data lives in PostgreSQL; the machine learning model reads it with SQL
queries, and its outputs (metrics, the trained model and a churn probability for every customer)
are written back to the database and displayed in a Streamlit web app.

![Architecture](docs/architecture.png)

## Two-way data flow

1. `src/load_data.py` — imports the Kaggle CSV into PostgreSQL once (`COPY` into a staging table, then
   `INSERT … SELECT` into normalised tables and a JSONB document table).
2. `src/train.py` — queries `v_customer_features` with SQL, preprocesses the rows, trains
   Logistic Regression and Random Forest, measures accuracy / precision / recall / F1 / ROC-AUC,
   and writes back:
   * `model_runs` — metrics, confusion matrix, hyper-parameters and the serialised model (BYTEA)
   * `predictions` — churn probability, predicted class and risk level for every customer
3. `src/benchmark.py` — compares the relational tables with the JSONB documents (query time,
   model pipeline time, F1-score, storage size) and stores the results in `benchmark_results`.
4. `app/streamlit_app.py` — reads predictions, metrics and benchmark results from PostgreSQL.
   The *New customer* form inserts a customer, loads the active model from `model_runs`,
   scores the customer and saves the prediction to `predictions`.

## Tech stack

| Component | Version |
|---|---|
| PostgreSQL (Docker image `postgres:16`) | 16 |
| Docker Desktop / Docker Compose | latest |
| Python | 3.12 |
| pandas, NumPy, scikit-learn, joblib | see `requirements.txt` |
| psycopg2-binary (PostgreSQL driver) | ≥ 2.9.10 |
| Streamlit, Altair | ≥ 1.50, ≥ 5.0 |

Dataset: [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) — 7,043 customers, 21 columns.

## Project structure

```
churn-db-ml/
├── docker-compose.yml          PostgreSQL 16 container (host port 5433)
├── requirements.txt
├── .env.example                optional connection settings
├── .streamlit/config.toml
├── sql/
│   ├── 01_schema.sql           tables, domains, indexes, views
│   └── 02_load_from_staging.sql
├── src/
│   ├── db.py                   connection + query helpers
│   ├── features.py             cleaning, normalisation, encoding
│   ├── load_data.py            step 1: CSV -> PostgreSQL
│   ├── train.py                step 2: SQL -> model -> PostgreSQL
│   └── benchmark.py            step 3: relational vs JSONB
├── app/streamlit_app.py        web interface
├── data/                       put the Kaggle CSV here
└── docs/                       architecture and ER diagrams (.dot / .mmd / .png / .svg)
```

## Setup and run

Requirements: Docker Desktop (running) and Python 3.12.

1. Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from Kaggle into `data/`.
2. Run the commands below from the project folder.

**Windows (PowerShell)**

```powershell
docker compose up -d
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m src.load_data
.\.venv\Scripts\python -m src.train
.\.venv\Scripts\python -m src.benchmark
.\.venv\Scripts\python -m streamlit run app\streamlit_app.py
```

**macOS / Linux**

```bash
docker compose up -d
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.load_data
.venv/bin/python -m src.train
.venv/bin/python -m src.benchmark
.venv/bin/python -m streamlit run app/streamlit_app.py
```

Open http://localhost:8501 in a browser.

### Configuration

Default connection: `localhost:5433`, database `churn_db`, user `churn_user`, password `churn_pass`.
To change them, copy `.env.example` to `.env` and edit the values (used by both Docker Compose and Python).

### Useful commands

```bash
docker exec -it churn_postgres psql -U churn_user -d churn_db   # SQL console
docker compose stop                                             # stop the database
docker compose down -v                                          # delete the container and its data
```

## Database design

![ER diagram](docs/er_diagram.png)

* **Relational model (3NF):** `customers`, `accounts`, `services` (1:1 with customers),
  `churn_labels` (label kept separate so new customers can exist without a label) and three lookup
  tables (`contract_types`, `payment_methods`, `internet_service_types`). Domains `addon_status` and
  `line_status` restrict repeated service values.
* **Document model:** `customers_json` stores the same customer as one nested JSONB document
  (`demographics`, `account`, `services.phone`, `services.internet`, `churn`) with a GIN index
  (`jsonb_path_ops`) and an expression index on the contract type.
* **ML output:** `model_runs`, `predictions`, `benchmark_results`.
* **Feature views:** `v_customer_features` (6-table JOIN) and `v_customer_features_json`
  (JSON path extraction) return identical columns, so the model can read from either structure.
