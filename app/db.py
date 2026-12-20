import os
from datetime import datetime, timedelta, timezone

from sqlalchemy import (
    Column, Date, DateTime, ForeignKey, Integer, LargeBinary, String, Time,
    UniqueConstraint, create_engine,
)
from sqlalchemy.orm import declarative_base, sessionmaker

IST = timezone(timedelta(hours=5, minutes=30))


def now_local() -> datetime:
    """Current time in IST as a naive datetime (stored as-is in the DB)."""
    return datetime.now(IST).replace(tzinfo=None)


DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./hfr.db")
# Some hosts give "postgres://..." but SQLAlchemy needs "postgresql://..."
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False)
Base = declarative_base()


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    name = Column(String(100), nullable=False)
    email = Column(String(120), nullable=True)
    embedding = Column(LargeBinary, nullable=False)  # face feature vector (float32)
    created_at = Column(DateTime, default=now_local)


class Attendance(Base):
    __tablename__ = "attendance"
    __table_args__ = (UniqueConstraint("user_id", "date", name="uq_user_date"),)
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    date = Column(Date, nullable=False)
    time = Column(Time, nullable=False)
    status = Column(String(20), default="Present")


class ActivityLog(Base):
    __tablename__ = "activity_log"
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    activity_type = Column(String(60), nullable=False)
    timestamp = Column(DateTime, default=now_local)


class SystemLog(Base):
    __tablename__ = "system_log"
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, nullable=True)
    message = Column(String(300), nullable=False)
    timestamp = Column(DateTime, default=now_local)
