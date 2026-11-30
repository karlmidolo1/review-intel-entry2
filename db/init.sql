CREATE TABLE IF NOT EXISTS predictions (
    run_id UUID NOT NULL,
    review_id BIGINT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    score DOUBLE PRECISION NOT NULL,
    text_length INTEGER NOT NULL CHECK (text_length >= 0),
    model_version TEXT NOT NULL,
    PRIMARY KEY (run_id, review_id)
);
