from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings


@lru_cache
def get_engine():
    return create_engine(get_settings().DATABASE_URL, pool_pre_ping=True)


@lru_cache
def _factory():
    return sessionmaker(get_engine(), expire_on_commit=False)


@contextmanager
def session_scope():
    """Commit on success, rollback on error."""
    s: Session = _factory()()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()
