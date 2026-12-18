CREATE TABLE IF NOT EXISTS prompts (
    id SERIAL PRIMARY KEY,
    text TEXT NOT NULL,
    label INTEGER NOT NULL CHECK (label IN (0, 1)),
    split TEXT NOT NULL,
    UNIQUE (text)
);

CREATE TABLE IF NOT EXISTS predictions (
    id SERIAL PRIMARY KEY,
    prompt_id INTEGER REFERENCES prompts(id),
    model_name TEXT NOT NULL,
    score DOUBLE PRECISION,
    latency_ms DOUBLE PRECISION
);