-- lead_id is not unique in the source (duplicates are removed in the pipeline)
CREATE TABLE IF NOT EXISTS raw_leads (
    id                         BIGSERIAL PRIMARY KEY,
    lead_id                    TEXT        NOT NULL,
    created_at                 TIMESTAMP   NOT NULL,
    product_type               TEXT,
    channel                    TEXT,
    device                     TEXT,
    partner                    TEXT,
    city                       TEXT,
    insurance_company          TEXT,
    payment_type               TEXT,
    minutes_since_abandonment  INTEGER,
    days_to_policy_expiry      INTEGER,
    price                      DOUBLE PRECISION,
    discount_percent           DOUBLE PRECISION,
    has_previous_purchase      SMALLINT,
    visited_offer_page         SMALLINT,
    incoming_call_last_24h     SMALLINT,
    sessions_last_7d           INTEGER,
    offer_views_last_7d        INTEGER,
    price_comparisons_last_7d  INTEGER,
    days_since_last_visit      DOUBLE PRECISION,
    expected_margin            DOUBLE PRECISION,
    completed_purchase         SMALLINT,
    loaded_at                  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_raw_leads_lead_id ON raw_leads (lead_id);
CREATE INDEX IF NOT EXISTS ix_raw_leads_created_at ON raw_leads (created_at);

CREATE TABLE IF NOT EXISTS model_registry (
    model_version   TEXT PRIMARY KEY,
    algorithm       TEXT        NOT NULL,
    trained_at      TIMESTAMPTZ NOT NULL,
    train_rows      INTEGER,
    train_data_end  TIMESTAMP,
    test_metrics    JSONB,
    artifact_path   TEXT
);

CREATE TABLE IF NOT EXISTS lead_scores (
    id              BIGSERIAL PRIMARY KEY,
    scoring_run_id  TEXT             NOT NULL,
    lead_id         TEXT             NOT NULL,
    score           DOUBLE PRECISION NOT NULL,
    expected_value  DOUBLE PRECISION,
    priority_rank   INTEGER          NOT NULL,
    priority_tier   TEXT             NOT NULL,
    model_version   TEXT             NOT NULL REFERENCES model_registry (model_version),
    scored_at       TIMESTAMPTZ      NOT NULL DEFAULT now(),
    UNIQUE (scoring_run_id, lead_id)
);
CREATE INDEX IF NOT EXISTS ix_lead_scores_lead_id ON lead_scores (lead_id);
CREATE INDEX IF NOT EXISTS ix_lead_scores_scored_at ON lead_scores (scored_at);

CREATE OR REPLACE VIEW latest_lead_scores AS
SELECT s.*
FROM lead_scores s
WHERE s.scoring_run_id = (
    SELECT scoring_run_id FROM lead_scores ORDER BY scored_at DESC LIMIT 1
);
