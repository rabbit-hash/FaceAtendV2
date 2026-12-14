from sqlalchemy import Boolean, Column, Float, Integer, String, Text, DateTime, ForeignKey, Time, Date, CheckConstraint
from sqlalchemy.orm import relationship
from .database import Base
import datetime


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255))
    email = Column(String(255), unique=True)
    password = Column(String(255))
    # Using String + CheckConstraint instead of Enum for PostgreSQL compatibility
    role = Column(String(20), default='mahasiswa')
    avatar_path = Column(String(512), nullable=True)
    __table_args__ = (
        CheckConstraint("role IN ('admin', 'dosen', 'mahasiswa')", name="ck_users_role"),
    )


class Student(Base):
    __tablename__ = "students"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    nim = Column(String(20), unique=True)
    name = Column(String(255))
    photo_path = Column(String(255), nullable=True)
    face_embedding = Column(Text, nullable=True)
    # V2: Multi-model embeddings JSON: {"buffalo_s": [...], "edgeface_xs": [...], "ghostfacenet_v2": [...]}
    face_embeddings = Column(Text, nullable=True)
    user = relationship("User")
    attendances = relationship("Attendance", back_populates="student")
    enrollments = relationship("Enrollment", back_populates="student")


class Lecturer(Base):
    __tablename__ = "lecturers"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    nip = Column(String(20), unique=True)
    name = Column(String(255))
    user = relationship("User")
    courses = relationship("Course", back_populates="lecturer")


class Course(Base):
    __tablename__ = "courses"
    id = Column(Integer, primary_key=True, index=True)
    code = Column(String(20), unique=True)
    name = Column(String(255))
    lecturer_id = Column(Integer, ForeignKey("lecturers.id"))
    credits = Column(Integer)
    lecturer = relationship("Lecturer", back_populates="courses")
    schedules = relationship("Schedule", back_populates="course")
    enrollments = relationship("Enrollment", back_populates="course")


class Schedule(Base):
    __tablename__ = "schedules"
    id = Column(Integer, primary_key=True, index=True)
    course_id = Column(Integer, ForeignKey("courses.id"))
    day = Column(String(10))
    start_time = Column(Time)
    end_time = Column(Time)
    room = Column(String(50))
    course = relationship("Course", back_populates="schedules")
    attendances = relationship("Attendance", back_populates="schedule")
    sessions = relationship("AttendanceSession", back_populates="schedule")
    overrides = relationship("ScheduleOverride", back_populates="schedule")
    __table_args__ = (
        CheckConstraint("day IN ('Senin', 'Selasa', 'Rabu', 'Kamis', 'Jumat')", name="ck_schedules_day"),
    )


class Enrollment(Base):
    __tablename__ = "enrollments"
    id = Column(Integer, primary_key=True, index=True)
    student_id = Column(Integer, ForeignKey("students.id"))
    course_id = Column(Integer, ForeignKey("courses.id"))
    enrolled_at = Column(DateTime, default=datetime.datetime.now)
    student = relationship("Student", back_populates="enrollments")
    course = relationship("Course", back_populates="enrollments")


class ScheduleOverride(Base):
    __tablename__ = "schedule_overrides"
    id = Column(Integer, primary_key=True, index=True)
    schedule_id = Column(Integer, ForeignKey("schedules.id"))
    original_date = Column(Date)
    replacement_date = Column(Date)
    new_start_time = Column(Time)
    new_end_time = Column(Time)
    new_room = Column(String(50), nullable=True)
    reason = Column(String(255), nullable=True)
    created_by_user_id = Column(Integer, ForeignKey("users.id"))
    created_at = Column(DateTime, default=datetime.datetime.now)
    updated_at = Column(DateTime, default=datetime.datetime.now, onupdate=datetime.datetime.now)
    schedule = relationship("Schedule", back_populates="overrides")
    created_by = relationship("User")


class AttendanceSession(Base):
    __tablename__ = "attendance_sessions"
    id = Column(Integer, primary_key=True, index=True)
    schedule_id = Column(Integer, ForeignKey("schedules.id"))
    opened_by_user_id = Column(Integer, ForeignKey("users.id"))
    started_at = Column(DateTime, default=datetime.datetime.now)
    ended_at = Column(DateTime, nullable=True)
    status = Column(String(20), default='open')
    schedule = relationship("Schedule", back_populates="sessions")
    opened_by = relationship("User")
    attendances = relationship("Attendance", back_populates="session")
    __table_args__ = (
        CheckConstraint("status IN ('open', 'closed', 'cancelled')", name="ck_sessions_status"),
    )


class Attendance(Base):
    __tablename__ = "attendances"
    id = Column(Integer, primary_key=True, index=True)
    student_id = Column(Integer, ForeignKey("students.id"))
    schedule_id = Column(Integer, ForeignKey("schedules.id"), nullable=True)
    session_id = Column(Integer, ForeignKey("attendance_sessions.id"), nullable=True)
    check_in_time = Column(DateTime, default=datetime.datetime.now)
    status = Column(String(20), default='hadir')
    # V2 telemetry fields
    model_used = Column(String(32), nullable=True)
    confidence_score = Column(Float, nullable=True)
    liveness_score = Column(Float, nullable=True)
    low_light_enhanced = Column(Boolean, default=False, nullable=True)
    student = relationship("Student", back_populates="attendances")
    schedule = relationship("Schedule", back_populates="attendances")
    session = relationship("AttendanceSession", back_populates="attendances")
    __table_args__ = (
        CheckConstraint("status IN ('hadir', 'terlambat')", name="ck_attendances_status"),
    )


class ExperimentLog(Base):
    """Structured telemetry log for FaceAttend V2 classroom experiments (E1, E2, E3 & Lux)."""
    __tablename__ = "experiment_logs"
    id = Column(Integer, primary_key=True, index=True)
    experiment_type = Column(String(24), index=True)  # E1_trigger | E2_recognition | E3_antispoof | lux_log
    session_id = Column(Integer, ForeignKey("attendance_sessions.id"), nullable=True)
    # Within-subject identifiers (Proposal Table III: G01-G06, P01-P30)
    group_id = Column(String(16), nullable=True, index=True)
    participant_id = Column(String(32), nullable=True, index=True)
    trial_no = Column(Integer, nullable=True)
    attack_type = Column(String(24), nullable=True)  # bona_fide | print | replay | non_trigger
    is_non_trigger = Column(Boolean, default=False, nullable=True)
    trigger_type = Column(String(24), nullable=True)  # high_five | thumbs_up | smile | manual
    lighting_condition = Column(String(16), nullable=True)  # normal | dim
    lux_value = Column(Float, nullable=True)
    model_name = Column(String(32), nullable=True)  # buffalo_s | edgeface_xs | ghostfacenet_v2
    zero_dce_enabled = Column(Boolean, default=False)
    liveness_enabled = Column(Boolean, default=True)
    # Trigger metrics (E1)
    trigger_response_ms = Column(Float, nullable=True)
    is_false_trigger = Column(Boolean, nullable=True)
    # Backend latency breakdown (ms) (E2)
    enhance_ms = Column(Float, nullable=True)
    detect_ms = Column(Float, nullable=True)
    liveness_ms = Column(Float, nullable=True)
    recognition_ms = Column(Float, nullable=True)
    total_backend_ms = Column(Float, nullable=True)
    # Recognition & FAS outputs (E2 & E3)
    faces_detected = Column(Integer, default=0)
    faces_live = Column(Integer, default=0)
    faces_spoof = Column(Integer, default=0)
    faces_recognized = Column(Integer, default=0)
    liveness_score = Column(Float, nullable=True)
    mn3_score = Column(Float, nullable=True)
    minifas_score = Column(Float, nullable=True)
    is_live_pred = Column(Boolean, nullable=True)
    recognition_score = Column(Float, nullable=True)
    predicted_label = Column(String(128), nullable=True)
    ground_truth_label = Column(String(128), nullable=True)  # student name/id or bona_fide/print/replay
    mean_luma = Column(Float, nullable=True)
    sharpness_score = Column(Float, nullable=True)
    metadata_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.now)
