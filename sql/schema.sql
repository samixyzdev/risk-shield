CREATE TABLE IF NOT EXISTS transactions (
    txn_id          TEXT PRIMARY KEY,
    user_id         TEXT NOT NULL,
    amount          NUMERIC(12, 2) NOT NULL,
    currency        TEXT NOT NULL DEFAULT 'USD',
    card_bin        TEXT NOT NULL,
    merchant_id     TEXT NOT NULL,
    merchant_category TEXT NOT NULL,
    device_id       TEXT NOT NULL,
    ip_address      TEXT NOT NULL,
    email           TEXT NOT NULL,
    billing_zip     TEXT NOT NULL,
    shipping_zip    TEXT NOT NULL,
    event_time      TIMESTAMP NOT NULL,
    is_fraud        BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS chargebacks (
    chargeback_id   TEXT PRIMARY KEY,
    txn_id          TEXT NOT NULL REFERENCES transactions(txn_id),
    reported_time   TIMESTAMP NOT NULL,
    reason_code     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS user_events (
    event_id        TEXT PRIMARY KEY,
    user_id         TEXT NOT NULL,
    event_type      TEXT NOT NULL,  -- login, password_change, address_change, device_add
    device_id       TEXT NOT NULL,
    ip_address      TEXT NOT NULL,
    event_time      TIMESTAMP NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_txn_user_time ON transactions(user_id, event_time);
CREATE INDEX IF NOT EXISTS idx_txn_device_time ON transactions(device_id, event_time);
CREATE INDEX IF NOT EXISTS idx_txn_time ON transactions(event_time);
CREATE INDEX IF NOT EXISTS idx_txn_card_bin ON transactions(card_bin);
CREATE INDEX IF NOT EXISTS idx_chargeback_txn ON chargebacks(txn_id);
CREATE INDEX IF NOT EXISTS idx_user_events_user_time ON user_events(user_id, event_time);
