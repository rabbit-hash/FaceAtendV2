from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from .database import engine, Base
from . import models

# Create tables
Base.metadata.create_all(bind=engine)

def run_light_migration():
    # Lightweight migration so existing databases get newer columns/tables without manual ALTER.
    # Uses PostgreSQL-compatible information_schema queries (works with Supabase).
    with engine.begin() as conn:
        # Add session_id column to attendances if missing
        column_exists = conn.execute(text("""
            SELECT COUNT(*) FROM information_schema.columns
            WHERE table_name = 'attendances'
              AND column_name = 'session_id'
        """)).scalar()
        if not column_exists:
            conn.execute(text("ALTER TABLE attendances ADD COLUMN session_id INTEGER NULL"))

        # Create enrollments table if missing
        enrollments_table = conn.execute(text("""
            SELECT COUNT(*) FROM information_schema.tables
            WHERE table_name = 'enrollments'
        """)).scalar()
        if not enrollments_table:
            conn.execute(text("""
                CREATE TABLE enrollments (
                    id SERIAL PRIMARY KEY,
                    student_id INTEGER NOT NULL,
                    course_id INTEGER NOT NULL,
                    enrolled_at TIMESTAMP NULL,
                    CONSTRAINT fk_enrollments_student FOREIGN KEY (student_id) REFERENCES students(id),
                    CONSTRAINT fk_enrollments_course FOREIGN KEY (course_id) REFERENCES courses(id)
                )
            """))

        # Create schedule_overrides table if missing
        overrides_table = conn.execute(text("""
            SELECT COUNT(*) FROM information_schema.tables
            WHERE table_name = 'schedule_overrides'
        """)).scalar()
        if not overrides_table:
            conn.execute(text("""
                CREATE TABLE schedule_overrides (
                    id SERIAL PRIMARY KEY,
                    schedule_id INTEGER NOT NULL,
                    original_date DATE NOT NULL,
                    replacement_date DATE NOT NULL,
                    new_start_time TIME NOT NULL,
                    new_end_time TIME NOT NULL,
                    new_room VARCHAR(50) NULL,
                    reason VARCHAR(255) NULL,
                    created_by_user_id INTEGER NOT NULL,
                    created_at TIMESTAMP NULL,
                    updated_at TIMESTAMP NULL,
                    CONSTRAINT fk_overrides_schedule FOREIGN KEY (schedule_id) REFERENCES schedules(id),
                    CONSTRAINT fk_overrides_user FOREIGN KEY (created_by_user_id) REFERENCES users(id)
                )
            """))

        # Add avatar_path column to users if missing
        avatar_col = conn.execute(text("""
            SELECT COUNT(*) FROM information_schema.columns
            WHERE table_name = 'users'
              AND column_name = 'avatar_path'
        """)).scalar()
        if not avatar_col:
            conn.execute(text("ALTER TABLE users ADD COLUMN avatar_path VARCHAR(512) NULL"))

        # Add face_embedding column to students if missing
        face_emb_col = conn.execute(text("""
            SELECT COUNT(*) FROM information_schema.columns
            WHERE table_name = 'students'
              AND column_name = 'face_embedding'
        """)).scalar()
        if not face_emb_col:
            conn.execute(text("ALTER TABLE students ADD COLUMN face_embedding TEXT NULL"))
        else:
            # Ensure column is TEXT (not VARCHAR) to fit 512-dim embeddings
            col_type = conn.execute(text("""
                SELECT data_type FROM information_schema.columns
                WHERE table_name = 'students'
                  AND column_name = 'face_embedding'
            """)).scalar()
            if col_type and col_type != 'text':
                conn.execute(text("ALTER TABLE students ALTER COLUMN face_embedding TYPE TEXT"))

        # Add face_embeddings (V2 multi-model JSON) column to students if missing
        face_embs_col = conn.execute(text("""
            SELECT COUNT(*) FROM information_schema.columns
            WHERE table_name = 'students'
              AND column_name = 'face_embeddings'
        """)).scalar()
        if not face_embs_col:
            conn.execute(text("ALTER TABLE students ADD COLUMN face_embeddings TEXT NULL"))

        # Add V2 telemetry columns to attendances if missing
        for col_name, col_def in [
            ("model_used", "VARCHAR(32) NULL"),
            ("confidence_score", "DOUBLE PRECISION NULL"),
            ("liveness_score", "DOUBLE PRECISION NULL"),
            ("low_light_enhanced", "BOOLEAN DEFAULT FALSE"),
        ]:
            exists = conn.execute(text(f"""
                SELECT COUNT(*) FROM information_schema.columns
                WHERE table_name = 'attendances'
                  AND column_name = '{col_name}'
            """)).scalar()
            if not exists:
                conn.execute(text(f"ALTER TABLE attendances ADD COLUMN {col_name} {col_def}"))

        # Add V2 Fase-1 experiment_logs metadata columns on PostgreSQL if missing
        for col_name, col_def in [
            ("group_id", "VARCHAR(16) NULL"),
            ("participant_id", "VARCHAR(32) NULL"),
            ("trial_no", "INTEGER NULL"),
            ("attack_type", "VARCHAR(24) NULL"),
            ("is_non_trigger", "BOOLEAN DEFAULT FALSE"),
            ("mn3_score", "DOUBLE PRECISION NULL"),
            ("minifas_score", "DOUBLE PRECISION NULL"),
        ]:
            exists = conn.execute(text(f"""
                SELECT COUNT(*) FROM information_schema.columns
                WHERE table_name = 'experiment_logs'
                  AND column_name = '{col_name}'
            """)).scalar()
            if not exists:
                conn.execute(text(f"ALTER TABLE experiment_logs ADD COLUMN {col_name} {col_def}"))

        # Add UNIQUE constraint on (student_id, session_id) in attendances to prevent duplicates
        uq_exists = conn.execute(text("""
            SELECT COUNT(*) FROM information_schema.table_constraints
            WHERE table_name = 'attendances'
              AND constraint_name = 'uq_attendance_student_session'
        """)).scalar()
        if not uq_exists:
            conn.execute(text("""
                ALTER TABLE attendances
                ADD CONSTRAINT uq_attendance_student_session UNIQUE (student_id, session_id)
            """))


def run_sqlite_light_migration():
    """Add newer V2 columns to existing local SQLite databases without losing data."""
    with engine.begin() as conn:
        cols = {
            row[1]
            for row in conn.execute(text("PRAGMA table_info(experiment_logs)")).fetchall()
        }
        if cols:
            for col_name, col_def in [
                ("group_id", "VARCHAR(16)"),
                ("participant_id", "VARCHAR(32)"),
                ("trial_no", "INTEGER"),
                ("attack_type", "VARCHAR(24)"),
                ("is_non_trigger", "BOOLEAN DEFAULT 0"),
                ("mn3_score", "FLOAT"),
                ("minifas_score", "FLOAT"),
            ]:
                if col_name not in cols:
                    conn.execute(text(f"ALTER TABLE experiment_logs ADD COLUMN {col_name} {col_def}"))


if "sqlite" not in str(engine.url):
    run_light_migration()
else:
    run_sqlite_light_migration()

app = FastAPI(title="FaceAttend V2 API", version="2.0.0")

# CORS - allow React frontend (Vite default 5173, fallback 5174-5176, CRA 3000)
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):(517[3-9]|3000)",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
_AVATARS = _STATIC_DIR / "avatars"
_AVATARS.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

from .routes import attendance, auth, courses, experiments, face, schedules, users

app.include_router(auth.router, prefix="/api/auth", tags=["Auth"])
app.include_router(users.router, prefix="/api/users", tags=["Users"])
app.include_router(attendance.router, prefix="/api/attendance", tags=["Attendance"])
app.include_router(face.router, prefix="/api/face", tags=["Face"])
app.include_router(courses.router, prefix="/api/courses", tags=["Courses"])
app.include_router(schedules.router, prefix="/api/schedules", tags=["Schedules"])
app.include_router(experiments.router, prefix="/api/experiments", tags=["Experiments"])


@app.get("/")
def root():
    return {
        "message": "FaceAttend V2 API is running!",
        "version": "2.0.0",
        "features": [
            "high_five_gesture_trigger",
            "multi_face_group_capture",
            "zero_dce_pp_low_light",
            "mobilenetv3_passive_anti_spoofing",
            "multi_model_fr_buffalo_s_edgeface_xs_ghostfacenet_v2",
        ],
    }