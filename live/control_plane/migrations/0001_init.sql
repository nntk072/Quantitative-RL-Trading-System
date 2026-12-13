-- Initial control-plane schema (PostgreSQL). Role grants (qrl_app: DML only) are an operator step
-- documented in docs/operations/runbooks/database_restore.md, not part of the migration.
CREATE TABLE runs (
    run_id          TEXT PRIMARY KEY,
    manifest_sha256 TEXT NOT NULL CHECK (manifest_sha256 ~ '^[0-9a-f]{64}$'),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE attempts (
    run_id      TEXT NOT NULL REFERENCES runs (run_id),
    attempt_no  INTEGER NOT NULL CHECK (attempt_no >= 1),
    status      TEXT NOT NULL CHECK (status IN ('running', 'succeeded', 'failed', 'interrupted')),
    PRIMARY KEY (run_id, attempt_no)
);

CREATE TABLE control_leases (
    lease_name      TEXT PRIMARY KEY,
    owner_id        TEXT NOT NULL,
    fencing_token   BIGINT NOT NULL CHECK (fencing_token >= 1),
    expires_at      TIMESTAMPTZ NOT NULL
);

CREATE TABLE intents (
    client_order_id TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL REFERENCES runs (run_id),
    symbol          TEXT NOT NULL,
    side            TEXT NOT NULL CHECK (side IN ('buy', 'sell')),
    kind            TEXT NOT NULL CHECK (kind IN ('market', 'limit')),
    lots            INTEGER NOT NULL CHECK (lots > 0),
    limit_ticks     BIGINT,
    state           TEXT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE fills (
    execution_id    TEXT PRIMARY KEY,
    client_order_id TEXT NOT NULL REFERENCES intents (client_order_id),
    lots            INTEGER NOT NULL CHECK (lots > 0),
    price_ticks     BIGINT NOT NULL,
    broker_sequence BIGINT NOT NULL
);

CREATE TABLE outbox (
    id           BIGSERIAL PRIMARY KEY,
    dedupe_key   TEXT NOT NULL UNIQUE,
    topic        TEXT NOT NULL,
    payload      JSONB NOT NULL,
    status       TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'sent')),
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX outbox_pending ON outbox (status, id) WHERE status = 'pending';

