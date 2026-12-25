ALTER TABLE intents
    ADD COLUMN venue TEXT NOT NULL DEFAULT 'legacy',
    ADD COLUMN account_id TEXT NOT NULL DEFAULT 'legacy',
    ADD COLUMN strategy_id TEXT NOT NULL DEFAULT 'legacy',
    ADD COLUMN payload JSONB,
    ADD COLUMN payload_hash TEXT CHECK (payload_hash ~ '^[0-9a-f]{64}$'),
    ADD COLUMN broker_order_id TEXT,
    ADD COLUMN parent_order_id TEXT REFERENCES intents (client_order_id),
    ADD COLUMN replaces_order_id TEXT REFERENCES intents (client_order_id),
    ADD COLUMN filled_lots INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN remaining_lots INTEGER GENERATED ALWAYS AS (lots - filled_lots) STORED,
    ADD COLUMN sequence_epoch BIGINT NOT NULL DEFAULT 0,
    ADD COLUMN status_sequence BIGINT NOT NULL DEFAULT -1,
    ADD COLUMN updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    ADD CONSTRAINT intents_broker_scope_unique UNIQUE (venue, account_id, broker_order_id),
    ADD CONSTRAINT intents_scope_identity UNIQUE (venue, account_id, client_order_id),
    ADD CONSTRAINT intents_fill_bounds CHECK (filled_lots BETWEEN 0 AND lots);

ALTER TABLE fills
    ADD COLUMN venue TEXT NOT NULL DEFAULT 'legacy',
    ADD COLUMN account_id TEXT NOT NULL DEFAULT 'legacy',
    ADD COLUMN payload JSONB,
    ADD COLUMN payload_hash TEXT CHECK (payload_hash ~ '^[0-9a-f]{64}$'),
    DROP CONSTRAINT fills_pkey,
    ADD PRIMARY KEY (venue, account_id, execution_id),
    ADD CONSTRAINT fills_scope_order FOREIGN KEY (venue, account_id, client_order_id)
        REFERENCES intents (venue, account_id, client_order_id);

-- Legacy fill contents are retained. The old repository did not enforce an order's
-- quantity when recording a fill, so hydrate only internally consistent projections.
UPDATE intents
SET filled_lots = totals.lots, state = CASE
    WHEN totals.lots = intents.lots AND intents.state IN ('sent', 'acked', 'partially_filled') THEN 'filled'
    WHEN totals.lots < intents.lots AND intents.state IN ('sent', 'acked') THEN 'partially_filled'
    ELSE intents.state
END
FROM (SELECT client_order_id, SUM(lots) AS lots FROM fills GROUP BY client_order_id) AS totals
WHERE intents.client_order_id = totals.client_order_id AND totals.lots <= intents.lots;

CREATE TABLE oms_submissions (
    venue TEXT NOT NULL,
    account_id TEXT NOT NULL,
    submission_id TEXT NOT NULL,
    client_order_id TEXT NOT NULL,
    operation TEXT NOT NULL CHECK (operation IN ('submit', 'cancel')),
    fencing_token BIGINT NOT NULL,
    marked_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (venue, account_id, submission_id),
    UNIQUE (venue, account_id, client_order_id, operation),
    FOREIGN KEY (venue, account_id, client_order_id) REFERENCES intents (venue, account_id, client_order_id)
);

CREATE TABLE oms_order_events (
    event_id BIGSERIAL PRIMARY KEY,
    venue TEXT NOT NULL,
    account_id TEXT NOT NULL,
    client_order_id TEXT,
    fencing_token BIGINT NOT NULL,
    kind TEXT NOT NULL,
    payload JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX oms_order_events_scope ON oms_order_events (venue, account_id, event_id);

CREATE TABLE oms_reconciliations (
    reconciliation_id BIGSERIAL PRIMARY KEY,
    venue TEXT NOT NULL,
    account_id TEXT NOT NULL,
    request_id TEXT NOT NULL,
    fencing_token BIGINT NOT NULL,
    snapshot JSONB NOT NULL,
    result JSONB NOT NULL,
    clean BOOLEAN NOT NULL,
    event_id_watermark BIGINT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    UNIQUE (venue, account_id, request_id)
);

CREATE TABLE oms_risk_latches (
    venue TEXT NOT NULL,
    account_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    source_event_id BIGINT NOT NULL REFERENCES oms_order_events (event_id),
    PRIMARY KEY (venue, account_id, kind)
);

CREATE TABLE oms_reservations (
    venue TEXT NOT NULL,
    account_id TEXT NOT NULL,
    client_order_id TEXT NOT NULL,
    risk_cents BIGINT NOT NULL CHECK (risk_cents >= 0),
    PRIMARY KEY (venue, account_id, client_order_id),
    FOREIGN KEY (venue, account_id, client_order_id) REFERENCES intents (venue, account_id, client_order_id)
);

CREATE FUNCTION reject_oms_history_change() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'OMS audit history is append-only';
END;
$$;

CREATE TRIGGER oms_submissions_append_only BEFORE UPDATE OR DELETE ON oms_submissions
    FOR EACH ROW EXECUTE FUNCTION reject_oms_history_change();
CREATE TRIGGER oms_order_events_append_only BEFORE UPDATE OR DELETE ON oms_order_events
    FOR EACH ROW EXECUTE FUNCTION reject_oms_history_change();
CREATE TRIGGER oms_reconciliations_append_only BEFORE UPDATE OR DELETE ON oms_reconciliations
    FOR EACH ROW EXECUTE FUNCTION reject_oms_history_change();
CREATE TRIGGER oms_reservations_append_only BEFORE UPDATE OR DELETE ON oms_reservations
    FOR EACH ROW EXECUTE FUNCTION reject_oms_history_change();
CREATE TRIGGER oms_risk_latches_append_only BEFORE UPDATE OR DELETE ON oms_risk_latches
    FOR EACH ROW EXECUTE FUNCTION reject_oms_history_change();
