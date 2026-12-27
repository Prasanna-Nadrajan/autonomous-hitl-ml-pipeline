from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
    func,
    inspect,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from src.config import DATABASE_URL

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def utcnow() -> datetime:
    """Returns a naive UTC datetime compatible with both SQLite and PostgreSQL columns."""
    return datetime.now(UTC).replace(tzinfo=None)


class InferenceLog(Base):
    __tablename__ = "inference_logs"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=utcnow, index=True)
    tenure = Column(Integer, nullable=False)
    MonthlyCharges = Column(Float, nullable=False)
    TotalCharges = Column(Float, nullable=False)
    Contract = Column(String, nullable=False)
    InternetService = Column(String, nullable=False)
    PaymentMethod = Column(String, nullable=False)
    PaperlessBilling = Column(String, nullable=False)
    TechSupport = Column(String, nullable=False)
    prediction = Column(Integer, nullable=False)
    churn_probability = Column(Float, nullable=False)
    model_version = Column(String, nullable=True)
    # Human-in-the-Loop (HITL) columns
    needs_review = Column(Boolean, default=False, nullable=False)
    human_label = Column(Integer, nullable=True)
    reviewed_at = Column(DateTime, nullable=True)


class DriftCheckLog(Base):
    __tablename__ = "drift_checks"

    id = Column(Integer, primary_key=True, index=True)
    checked_at = Column(DateTime, default=utcnow, index=True, nullable=False)
    window_size = Column(Integer, nullable=False)
    sample_count = Column(Integer, nullable=False)
    min_log_id = Column(Integer, nullable=True)
    max_log_id = Column(Integer, nullable=True)
    drifted = Column(Boolean, nullable=False, default=False)
    data_drifted = Column(Boolean, nullable=False, default=False)
    concept_drifted = Column(Boolean, nullable=False, default=False)
    drift_share = Column(Float, nullable=False, default=0.0)
    drifted_columns_count = Column(Integer, nullable=False, default=0)
    total_features = Column(Integer, nullable=False, default=0)
    drifted_columns_json = Column(Text, nullable=False, default="[]")
    feature_scores_json = Column(Text, nullable=False, default="[]")
    hitl_sample_count = Column(Integer, nullable=False, default=0)
    hitl_accuracy = Column(Float, nullable=True)
    trigger_reason = Column(String, nullable=False, default="none")


class ModelPromotionLog(Base):
    __tablename__ = "model_promotions"

    id = Column(Integer, primary_key=True, index=True)
    promoted_at = Column(DateTime, default=utcnow, index=True, nullable=False)
    model_name = Column(String, nullable=False)
    model_version = Column(String, nullable=False)
    previous_version = Column(String, nullable=True)
    challenger_roc_auc = Column(Float, nullable=True)
    champion_roc_auc = Column(Float, nullable=True)
    roc_auc_delta = Column(Float, nullable=True)
    trigger_source = Column(String, nullable=False, default="manual")
    reviewer_notes = Column(String, nullable=True)


class PipelineState(Base):
    __tablename__ = "pipeline_state"

    id = Column(Integer, primary_key=True, default=1)
    last_promoted_log_id = Column(Integer, nullable=False, default=0)
    last_checked_log_id = Column(Integer, nullable=False, default=0)
    last_promotion_at = Column(DateTime, nullable=True)
    active_champion_version = Column(String, nullable=True)


def init_db(target_engine: Engine | None = None) -> None:
    """Creates missing tables and safely migrates new columns across Postgres and SQLite."""
    db_engine = target_engine or engine
    Base.metadata.create_all(bind=db_engine)

    inspector = inspect(db_engine)
    if "inference_logs" in inspector.get_table_names():
        existing_cols = {col["name"] for col in inspector.get_columns("inference_logs")}
        migrations = {
            "model_version": "VARCHAR",
            "needs_review": "BOOLEAN DEFAULT FALSE NOT NULL",
            "human_label": "INTEGER",
            "reviewed_at": "TIMESTAMP",
        }
        with db_engine.begin() as conn:
            for col_name, col_type in migrations.items():
                if col_name not in existing_cols:
                    conn.execute(text(f"ALTER TABLE inference_logs ADD COLUMN {col_name} {col_type};"))

    factory = sessionmaker(autocommit=False, autoflush=False, bind=db_engine)
    with factory() as session:
        if session.get(PipelineState, 1) is None:
            session.add(PipelineState(id=1, last_promoted_log_id=0, last_checked_log_id=0))
            session.commit()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a SQLAlchemy session with safe rollback and close."""
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@contextmanager
def session_scope(session_factory=None) -> Generator[Session, None, None]:
    """Transactional context manager for background scripts and pipeline tasks."""
    factory = session_factory or SessionLocal
    db = factory()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def get_or_create_pipeline_state(db: Session) -> PipelineState:
    """Fetches or initializes the singleton PipelineState row."""
    state = db.get(PipelineState, 1)
    if state is None:
        state = PipelineState(id=1, last_promoted_log_id=0, last_checked_log_id=0)
        db.add(state)
        db.flush()
    return state


def get_max_inference_log_id(db: Session) -> int:
    """Returns the highest InferenceLog.id currently persisted, or 0 if empty."""
    max_id = db.query(func.max(InferenceLog.id)).scalar()
    return int(max_id or 0)


def update_promotion_watermark(
    db: Session,
    model_version: str,
    max_log_id: int | None = None,
) -> PipelineState:
    """Advances the drift watermark upon model promotion so old rows do not re-trigger healing."""
    state = get_or_create_pipeline_state(db)
    resolved_max_id = max_log_id if max_log_id is not None else get_max_inference_log_id(db)
    state.last_promoted_log_id = max(state.last_promoted_log_id, resolved_max_id)
    state.last_checked_log_id = max(state.last_checked_log_id, resolved_max_id)
    state.last_promotion_at = utcnow()
    state.active_champion_version = str(model_version)
    db.flush()
    return state
