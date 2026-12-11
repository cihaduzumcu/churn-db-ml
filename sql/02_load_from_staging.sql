-- =====================================================================
-- Move raw CSV rows from staging_telco into the normalised tables
-- and build the JSONB document collection.
-- =====================================================================

-- Lookup tables
INSERT INTO contract_types (name)
SELECT DISTINCT TRIM(contract) FROM staging_telco ORDER BY 1;

INSERT INTO payment_methods (name)
SELECT DISTINCT TRIM(payment_method) FROM staging_telco ORDER BY 1;

INSERT INTO internet_service_types (name)
SELECT DISTINCT TRIM(internet_service) FROM staging_telco ORDER BY 1;

-- Customers (text 'Yes'/'No' and '0'/'1' converted to BOOLEAN)
INSERT INTO customers (customer_id, gender, senior_citizen, partner, dependents)
SELECT TRIM(customer_id),
       TRIM(gender),
       TRIM(senior_citizen) = '1',
       TRIM(partner)        = 'Yes',
       TRIM(dependents)     = 'Yes'
FROM staging_telco;

-- Accounts (blank TotalCharges -> NULL)
INSERT INTO accounts (customer_id, tenure_months, contract_type_id, payment_method_id,
                      paperless_billing, monthly_charges, total_charges)
SELECT TRIM(s.customer_id),
       TRIM(s.tenure)::smallint,
       ct.contract_type_id,
       pm.payment_method_id,
       TRIM(s.paperless_billing) = 'Yes',
       TRIM(s.monthly_charges)::numeric(8,2),
       NULLIF(TRIM(s.total_charges), '')::numeric(10,2)
FROM staging_telco s
JOIN contract_types  ct ON ct.name = TRIM(s.contract)
JOIN payment_methods pm ON pm.name = TRIM(s.payment_method);

-- Services
INSERT INTO services (customer_id, phone_service, multiple_lines, internet_service_type_id,
                      online_security, online_backup, device_protection, tech_support,
                      streaming_tv, streaming_movies)
SELECT TRIM(s.customer_id),
       TRIM(s.phone_service) = 'Yes',
       TRIM(s.multiple_lines),
       ist.internet_service_type_id,
       TRIM(s.online_security),
       TRIM(s.online_backup),
       TRIM(s.device_protection),
       TRIM(s.tech_support),
       TRIM(s.streaming_tv),
       TRIM(s.streaming_movies)
FROM staging_telco s
JOIN internet_service_types ist ON ist.name = TRIM(s.internet_service);

-- Labels
INSERT INTO churn_labels (customer_id, churned)
SELECT TRIM(customer_id), TRIM(churn) = 'Yes'
FROM staging_telco;

-- Document collection: one nested JSONB document per customer
INSERT INTO customers_json (customer_id, doc)
SELECT customer_id,
       jsonb_build_object(
           'customer_id', customer_id,
           'demographics', jsonb_build_object(
               'gender',         gender,
               'senior_citizen', senior_citizen,
               'partner',        partner,
               'dependents',     dependents),
           'account', jsonb_build_object(
               'tenure_months',     tenure_months,
               'contract',          contract,
               'payment_method',    payment_method,
               'paperless_billing', paperless_billing,
               'monthly_charges',   monthly_charges,
               'total_charges',     total_charges),
           'services', jsonb_build_object(
               'phone', jsonb_build_object(
                   'phone_service',  phone_service,
                   'multiple_lines', multiple_lines),
               'internet', jsonb_build_object(
                   'type',              internet_service,
                   'online_security',   online_security,
                   'online_backup',     online_backup,
                   'device_protection', device_protection,
                   'tech_support',      tech_support,
                   'streaming_tv',      streaming_tv,
                   'streaming_movies',  streaming_movies)),
           'churn', churned)
FROM v_customer_features;

DROP TABLE staging_telco;

ANALYZE;
