PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS users (
    user_id        TEXT PRIMARY KEY,                 -- UUID
    display_name   TEXT NOT NULL,
    preferred_lang TEXT NOT NULL DEFAULT 'en',
    cloud_account  TEXT,                             -- NULL until linked
    settings_json  TEXT NOT NULL DEFAULT '{}',       -- thresholds, voice, etc.
    created_at     REAL NOT NULL,
    updated_at     REAL NOT NULL,
    deleted_at     REAL                              -- tombstone for sync
);

-- One row per drive/session.
CREATE TABLE IF NOT EXISTS monitoring_records (
    record_id        TEXT PRIMARY KEY,
    user_id          TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    started_at       REAL NOT NULL,
    ended_at         REAL,
    avg_fatigue      REAL,
    max_fatigue      REAL,
    alert_count      INTEGER NOT NULL DEFAULT 0,
    summary          TEXT,
    updated_at       REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_records_user_time ON monitoring_records(user_id, started_at DESC);

-- Event-level log (state changes and safety prompts, not per-frame).
CREATE TABLE IF NOT EXISTS monitoring_logs (
    log_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    record_id        TEXT NOT NULL REFERENCES monitoring_records(record_id) ON DELETE CASCADE,
    ts               REAL NOT NULL,
    driver_state     TEXT NOT NULL,                  -- ATTENTIVE, EYES_CLOSED, HEAD_DROP, YAWNING, DISTRACTED, POSTURE, NO_FACE, SENSOR_LOST
    drowsiness_level TEXT NOT NULL CHECK (drowsiness_level IN ('ALERT','MILD','MODERATE','HIGH')),
    fatigue_score    REAL,
    ear              REAL,
    mar              REAL,
    safety_prompt    TEXT,                           -- text/ID of warning issued, NULL if none
    emotion          TEXT,                           -- speech-emotion label, if available
    synced           INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_logs_record_ts ON monitoring_logs(record_id, ts);
CREATE INDEX IF NOT EXISTS idx_logs_unsynced ON monitoring_logs(synced) WHERE synced = 0;

-- Per-driver calibration baselines (Implementation ch. 6.2); the newest row is the active profile.
CREATE TABLE IF NOT EXISTS calibration_profiles (
    profile_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id          TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    created_at       REAL NOT NULL,
    frames           INTEGER NOT NULL,
    profile_json     TEXT NOT NULL                   -- {"base": {...}, "sigma": {...}, ...}
);
CREATE INDEX IF NOT EXISTS idx_calibration_user_time ON calibration_profiles(user_id, created_at DESC);

-- Drowsiness episodes: every candidate the 2-of-3 gate raised, what the LLM decided, and why
-- (kept as feedback / labels for retraining).
CREATE TABLE IF NOT EXISTS drowsiness_episodes (
    episode_id       TEXT PRIMARY KEY,
    record_id        TEXT NOT NULL REFERENCES monitoring_records(record_id) ON DELETE CASCADE,
    started_at       REAL NOT NULL,                  -- wall clock
    ended_at         REAL,
    initial_class    TEXT NOT NULL,                  -- yawn | severe_drowsy
    peak_class       TEXT NOT NULL,
    llm_decision     TEXT,                           -- confirmed | dismissed | NULL (undecided)
    decided_at       REAL,
    end_reason       TEXT,                           -- cleared | dismissed | enrollment | shutdown
    start_json       TEXT NOT NULL                   -- the structured event the agent received
);
CREATE INDEX IF NOT EXISTS idx_episodes_record ON drowsiness_episodes(record_id, started_at);

-- Everything that happened inside an episode, in order: model updates, the companion's lines,
-- the driver's replies (with reply latency) and the LLM's assessments.
CREATE TABLE IF NOT EXISTS episode_log (
    log_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    episode_id       TEXT NOT NULL REFERENCES drowsiness_episodes(episode_id) ON DELETE CASCADE,
    ts               REAL NOT NULL,
    kind             TEXT NOT NULL,                  -- model | companion | driver | no_reply | assessment | decision | error | end
    text             TEXT,
    reply_latency_s  REAL,
    assessment       TEXT,                           -- confirmed | dismissed | unsure
    data_json        TEXT                            -- probabilities, state, etc.
);
CREATE INDEX IF NOT EXISTS idx_episode_log ON episode_log(episode_id, ts);

-- Sync bookkeeping.
CREATE TABLE IF NOT EXISTS sync_state (
    id               INTEGER PRIMARY KEY CHECK (id = 1),
    last_success_at  REAL,
    last_attempt_at  REAL,
    last_bundle_hash TEXT,
    last_error       TEXT
);
INSERT OR IGNORE INTO sync_state(id) VALUES (1);

CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL);
INSERT INTO schema_version(version) SELECT 1 WHERE NOT EXISTS (SELECT 1 FROM schema_version);
