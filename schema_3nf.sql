-- ============================================================================
-- Bilgisayarlı Görü ve Zaman Serisi Analizi ile Otonom Antrenman Form Analizi
-- 3NF (Üçüncü Normal Form) SQLite Veritabanı Şeması
-- Hazırlayan: Emre Durak (232511049) | Kırşehir Ahi Evran Üniversitesi
-- Dışa Aktarım Tarihi: 2026-11-25 21:17:34
-- Not: keypoints tablosuna yalnızca visibility > 0.75 eklemler kaydedilir.
-- ============================================================================

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS videos (
    video_id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL UNIQUE,
    fps REAL NOT NULL,
    total_frames INTEGER NOT NULL,
    processed_frames INTEGER NOT NULL,
    duration_sec REAL NOT NULL,
    predicted_exercise TEXT,
    confidence REAL,
    rep_count INTEGER,
    primary_joint TEXT,
    rom_deg REAL,
    form_score REAL,
    form_status TEXT,
    warnings TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS frames (
    frame_id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id INTEGER NOT NULL,
    frame_index INTEGER NOT NULL,
    timestamp_sec REAL NOT NULL,
    FOREIGN KEY (video_id) REFERENCES videos(video_id) ON DELETE CASCADE,
    UNIQUE(video_id, frame_index)
);

CREATE TABLE IF NOT EXISTS keypoints (
    keypoint_id INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id INTEGER NOT NULL,
    landmark_id INTEGER NOT NULL,
    x REAL NOT NULL,
    y REAL NOT NULL,
    z REAL NOT NULL,
    visibility REAL NOT NULL,
    FOREIGN KEY (frame_id) REFERENCES frames(frame_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS angles (
    angle_id INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id INTEGER NOT NULL,
    joint_name TEXT NOT NULL,
    raw_angle_deg REAL NOT NULL,
    smoothed_angle_deg REAL NOT NULL,
    is_valid_form INTEGER NOT NULL DEFAULT 1,
    FOREIGN KEY (frame_id) REFERENCES frames(frame_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_frames_video ON frames(video_id);
CREATE INDEX IF NOT EXISTS idx_keypoints_frame ON keypoints(frame_id);
CREATE INDEX IF NOT EXISTS idx_angles_frame ON angles(frame_id);
