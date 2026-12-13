"""
Seed initial demo data into the local SQLite database for FaceAttend V2.
Idempotent: safe to run multiple times without creating duplicates.

Creates:
  - Admin     : admin@faceattend.com     / admin123
  - Dosen     : dosen@faceattend.com     / dosen123  (Pak Gatot)
  - Mahasiswa : radith@faceattend.com    / mahasiswa123 (Radith Akram)
                ghani@faceattend.com     / mahasiswa123 (Muhammad Ghani)
                nabil@faceattend.com     / mahasiswa123 (Muhammad Nabil)
  - Course    : COMP6047 — Computer Vision & Face Anti-Spoofing
  - Schedule  : Senin 08:00 - 10:00 (Ruang A101)
  - Enrollments for all 3 demo students
"""

from __future__ import annotations

import datetime
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app.auth import hash_password  # noqa: E402
from app.database import Base, SessionLocal, engine  # noqa: E402
from app.models import Course, Enrollment, Lecturer, Schedule, Student, User  # noqa: E402


def _get_or_create_user(db, *, name: str, email: str, password: str, role: str) -> User:
    u = db.query(User).filter(User.email == email).first()
    if u:
        return u
    u = User(name=name, email=email, password=hash_password(password), role=role)
    db.add(u)
    db.commit()
    db.refresh(u)
    return u


def seed() -> None:
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        # 1. Admin
        _get_or_create_user(
            db,
            name="Administrator",
            email="admin@faceattend.com",
            password="admin123",
            role="admin",
        )

        # 2. Dosen
        dosen_u = _get_or_create_user(
            db,
            name="Pak Gatot",
            email="dosen@faceattend.com",
            password="dosen123",
            role="dosen",
        )
        lecturer = db.query(Lecturer).filter(Lecturer.user_id == dosen_u.id).first()
        if not lecturer:
            lecturer = Lecturer(user_id=dosen_u.id, nip="D1001", name=dosen_u.name)
            db.add(lecturer)
            db.commit()
            db.refresh(lecturer)

        # 3. Mahasiswa (Kelompok 12 demo roster)
        demo_students = [
            ("2702000001", "Radith Akram", "radith@faceattend.com"),
            ("2702000002", "Muhammad Ghani", "ghani@faceattend.com"),
            ("2702000003", "Muhammad Nabil", "nabil@faceattend.com"),
        ]
        student_objs = []
        for nim, name, email in demo_students:
            su = _get_or_create_user(
                db, name=name, email=email, password="mahasiswa123", role="mahasiswa"
            )
            st = db.query(Student).filter(Student.user_id == su.id).first()
            if not st:
                st = Student(user_id=su.id, nim=nim, name=name)
                db.add(st)
                db.commit()
                db.refresh(st)
            student_objs.append(st)

        # 4. Course
        course = db.query(Course).filter(Course.code == "COMP6047").first()
        if not course:
            course = Course(
                code="COMP6047",
                name="Computer Vision & Face Anti-Spoofing",
                lecturer_id=lecturer.id,
                credits=3,
            )
            db.add(course)
            db.commit()
            db.refresh(course)

        # 5. Schedule
        schedule = (
            db.query(Schedule).filter(Schedule.course_id == course.id).first()
        )
        if not schedule:
            schedule = Schedule(
                course_id=course.id,
                day="Senin",
                start_time=datetime.time(8, 0),
                end_time=datetime.time(10, 0),
                room="A101",
            )
            db.add(schedule)
            db.commit()
            db.refresh(schedule)

        # 6. Enrollments
        for st in student_objs:
            exists = (
                db.query(Enrollment)
                .filter(Enrollment.student_id == st.id, Enrollment.course_id == course.id)
                .first()
            )
            if not exists:
                db.add(Enrollment(student_id=st.id, course_id=course.id))
        db.commit()

        print("OK: SQLite demo data ready!")
        print("  Admin     : admin@faceattend.com  / admin123")
        print("  Dosen     : dosen@faceattend.com  / dosen123")
        print("  Mahasiswa : radith@faceattend.com / mahasiswa123")
    finally:
        db.close()


if __name__ == "__main__":
    seed()
