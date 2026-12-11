-- =====================================================================
-- Customer Churn Prediction - PostgreSQL schema
-- Re-runnable: drops and recreates every object used by the project.
-- =====================================================================

DROP VIEW  IF EXISTS v_customer_features_json;
DROP VIEW  IF EXISTS v_customer_features;
DROP TABLE IF EXISTS benchmark_results, predictions, model_runs, customers_json,
                     churn_labels, services, accounts, customers,
                     internet_service_types, payment_methods, contract_types,
                     staging_telco CASCADE;
DROP DOMAIN IF EXISTS addon_status;
DROP DOMAIN IF EXISTS line_status;

-- ---------------------------------------------------------------------
-- Domains: allowed values for repeated service columns
-- ---------------------------------------------------------------------
CREATE DOMAIN addon_status AS VARCHAR(20)
    CHECK (VALUE IN ('Yes', 'No', 'No internet service'));

CREATE DOMAIN line_status AS VARCHAR(20)
    CHECK (VALUE IN ('Yes', 'No', 'No phone service'));

-- ---------------------------------------------------------------------
-- Staging table: raw CSV rows, every column as text (dropped after load)
-- ---------------------------------------------------------------------
CREATE TABLE staging_telco (
    customer_id        TEXT,
    gender             TEXT,
    senior_citizen     TEXT,
    partner            TEXT,
    dependents         TEXT,
    tenure             TEXT,
    phone_service      TEXT,
    multiple_lines     TEXT,
    internet_service   TEXT,
    online_security    TEXT,
    online_backup      TEXT,
    device_protection  TEXT,
    tech_support       TEXT,
    streaming_tv       TEXT,
    streaming_movies   TEXT,
    contract           TEXT,
    paperless_billing  TEXT,
    payment_method     TEXT,
    monthly_charges    TEXT,
    total_charges      TEXT,
    churn              TEXT
);

-- ---------------------------------------------------------------------
-- Lookup tables (normalisation of repeated category values)
-- ---------------------------------------------------------------------
CREATE TABLE contract_types (
    contract_type_id  SMALLSERIAL PRIMARY KEY,
    name              VARCHAR(30) NOT NULL UNIQUE
);

CREATE TABLE payment_methods (
    payment_method_id SMALLSERIAL PRIMARY KEY,
    name              VARCHAR(40) NOT NULL UNIQUE
);

CREATE TABLE internet_service_types (
    internet_service_type_id SMALLSERIAL PRIMARY KEY,
    name                     VARCHAR(20) NOT NULL UNIQUE
);

-- ---------------------------------------------------------------------
-- Core relational model
-- ---------------------------------------------------------------------
CREATE TABLE customers (
    customer_id     VARCHAR(20) PRIMARY KEY,
    gender          VARCHAR(10) NOT NULL CHECK (gender IN ('Female', 'Male')),
    senior_citizen  BOOLEAN     NOT NULL,
    partner         BOOLEAN     NOT NULL,
    dependents      BOOLEAN     NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE accounts (
    customer_id       VARCHAR(20)   PRIMARY KEY
                      REFERENCES customers (customer_id) ON DELETE CASCADE,
    tenure_months     SMALLINT      NOT NULL CHECK (tenure_months >= 0),
    contract_type_id  SMALLINT      NOT NULL REFERENCES contract_types,
    payment_method_id SMALLINT      NOT NULL REFERENCES payment_methods,
    paperless_billing BOOLEAN       NOT NULL,
    monthly_charges   NUMERIC(8,2)  NOT NULL CHECK (monthly_charges >= 0),
    total_charges     NUMERIC(10,2) CHECK (total_charges >= 0)   -- NULL = not billed yet
);

CREATE TABLE services (
    customer_id               VARCHAR(20)  PRIMARY KEY
                              REFERENCES customers (customer_id) ON DELETE CASCADE,
    phone_service             BOOLEAN      NOT NULL,
    multiple_lines            line_status  NOT NULL,
    internet_service_type_id  SMALLINT     NOT NULL REFERENCES internet_service_types,
    online_security           addon_status NOT NULL,
    online_backup             addon_status NOT NULL,
    device_protection         addon_status NOT NULL,
    tech_support              addon_status NOT NULL,
    streaming_tv              addon_status NOT NULL,
    streaming_movies          addon_status NOT NULL
);

-- Target label kept in its own table: new customers have no label yet.
CREATE TABLE churn_labels (
    customer_id  VARCHAR(20) PRIMARY KEY
                 REFERENCES customers (customer_id) ON DELETE CASCADE,
    churned      BOOLEAN     NOT NULL,
    labeled_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_accounts_contract_charges ON accounts (contract_type_id, monthly_charges);
CREATE INDEX idx_accounts_payment_method   ON accounts (payment_method_id);
CREATE INDEX idx_services_internet_type    ON services (internet_service_type_id);

-- ---------------------------------------------------------------------
-- Document model: the same customers stored as one JSONB document each
-- ---------------------------------------------------------------------
CREATE TABLE customers_json (
    customer_id  VARCHAR(20) PRIMARY KEY,
    doc          JSONB       NOT NULL
);

CREATE INDEX idx_customers_json_doc      ON customers_json USING GIN (doc jsonb_path_ops);
CREATE INDEX idx_customers_json_contract ON customers_json ((doc #>> '{account,contract}'));

-- ---------------------------------------------------------------------
-- Machine learning results written back to the database
-- ---------------------------------------------------------------------
CREATE TABLE model_runs (
    run_id            SERIAL PRIMARY KEY,
    model_name        VARCHAR(50)  NOT NULL,
    data_source       VARCHAR(20)  NOT NULL DEFAULT 'relational',
    trained_at        TIMESTAMPTZ  NOT NULL DEFAULT now(),
    train_rows        INT          NOT NULL,
    test_rows         INT          NOT NULL,
    accuracy          NUMERIC(6,4) NOT NULL,
    precision_score   NUMERIC(6,4) NOT NULL,
    recall_score      NUMERIC(6,4) NOT NULL,
    f1_score          NUMERIC(6,4) NOT NULL,
    roc_auc           NUMERIC(6,4) NOT NULL,
    confusion_matrix  JSONB        NOT NULL,          -- {"tn":..,"fp":..,"fn":..,"tp":..}
    params            JSONB        NOT NULL,
    fetch_seconds     NUMERIC(10,4) NOT NULL,
    train_seconds     NUMERIC(10,4) NOT NULL,
    is_active         BOOLEAN      NOT NULL DEFAULT false,
    model_blob        BYTEA        NOT NULL           -- serialised scikit-learn pipeline
);

-- At most one active (deployed) model
CREATE UNIQUE INDEX uq_model_runs_one_active ON model_runs (is_active) WHERE is_active;

CREATE TABLE predictions (
    prediction_id      BIGSERIAL PRIMARY KEY,
    run_id             INT          NOT NULL REFERENCES model_runs ON DELETE CASCADE,
    customer_id        VARCHAR(20)  NOT NULL REFERENCES customers ON DELETE CASCADE,
    churn_probability  NUMERIC(5,4) NOT NULL CHECK (churn_probability BETWEEN 0 AND 1),
    predicted_churn    BOOLEAN      NOT NULL,
    risk_level         VARCHAR(10)  NOT NULL CHECK (risk_level IN ('Low', 'Medium', 'High')),
    in_test_set        BOOLEAN      NOT NULL DEFAULT false,
    source             VARCHAR(10)  NOT NULL DEFAULT 'batch' CHECK (source IN ('batch', 'app')),
    predicted_at       TIMESTAMPTZ  NOT NULL DEFAULT now(),
    UNIQUE (run_id, customer_id)
);

CREATE INDEX idx_predictions_customer ON predictions (customer_id);
CREATE INDEX idx_predictions_run_risk ON predictions (run_id, risk_level);

CREATE TABLE benchmark_results (
    benchmark_id  SERIAL PRIMARY KEY,
    structure     VARCHAR(20)   NOT NULL CHECK (structure IN ('relational', 'jsonb')),
    test_name     VARCHAR(80)   NOT NULL,
    metric        VARCHAR(30)   NOT NULL,
    value         NUMERIC(14,4) NOT NULL,
    unit          VARCHAR(10)   NOT NULL,
    repetitions   INT           NOT NULL DEFAULT 1,
    measured_at   TIMESTAMPTZ   NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------
-- Feature views: what the model reads (one per storage structure)
-- ---------------------------------------------------------------------
CREATE VIEW v_customer_features AS
SELECT customer_id,
       c.gender,
       c.senior_citizen,
       c.partner,
       c.dependents,
       a.tenure_months,
       ct.name   AS contract,
       pm.name   AS payment_method,
       a.paperless_billing,
       a.monthly_charges,
       a.total_charges,
       s.phone_service,
       s.multiple_lines::text    AS multiple_lines,
       ist.name  AS internet_service,
       s.online_security::text   AS online_security,
       s.online_backup::text     AS online_backup,
       s.device_protection::text AS device_protection,
       s.tech_support::text      AS tech_support,
       s.streaming_tv::text      AS streaming_tv,
       s.streaming_movies::text  AS streaming_movies,
       cl.churned
FROM customers c
JOIN accounts a                USING (customer_id)
JOIN services s                USING (customer_id)
JOIN contract_types ct         ON ct.contract_type_id = a.contract_type_id
JOIN payment_methods pm        ON pm.payment_method_id = a.payment_method_id
JOIN internet_service_types ist ON ist.internet_service_type_id = s.internet_service_type_id
LEFT JOIN churn_labels cl      USING (customer_id);

CREATE VIEW v_customer_features_json AS
SELECT customer_id,
       doc #>> '{demographics,gender}'                       AS gender,
       (doc #>> '{demographics,senior_citizen}')::boolean    AS senior_citizen,
       (doc #>> '{demographics,partner}')::boolean           AS partner,
       (doc #>> '{demographics,dependents}')::boolean        AS dependents,
       (doc #>> '{account,tenure_months}')::smallint         AS tenure_months,
       doc #>> '{account,contract}'                          AS contract,
       doc #>> '{account,payment_method}'                    AS payment_method,
       (doc #>> '{account,paperless_billing}')::boolean      AS paperless_billing,
       (doc #>> '{account,monthly_charges}')::numeric(8,2)   AS monthly_charges,
       (doc #>> '{account,total_charges}')::numeric(10,2)    AS total_charges,
       (doc #>> '{services,phone,phone_service}')::boolean   AS phone_service,
       doc #>> '{services,phone,multiple_lines}'             AS multiple_lines,
       doc #>> '{services,internet,type}'                    AS internet_service,
       doc #>> '{services,internet,online_security}'         AS online_security,
       doc #>> '{services,internet,online_backup}'           AS online_backup,
       doc #>> '{services,internet,device_protection}'       AS device_protection,
       doc #>> '{services,internet,tech_support}'            AS tech_support,
       doc #>> '{services,internet,streaming_tv}'            AS streaming_tv,
       doc #>> '{services,internet,streaming_movies}'        AS streaming_movies,
       (doc ->> 'churn')::boolean                            AS churned
FROM customers_json;
