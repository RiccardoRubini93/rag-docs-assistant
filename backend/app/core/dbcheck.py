from sqlalchemy import create_engine, text

from app.core.config import get_settings


def check_database() -> bool:
    engine = create_engine(get_settings().DATABASE_URL, pool_pre_ping=True)
    try:
        with engine.connect() as c:
            c.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
    finally:
        engine.dispose()
