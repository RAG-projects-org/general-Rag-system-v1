from src.helpers.config import get_settings


class BaseDataBaseModel:
    """Base repository class providing settings and async session access."""

    def __init__(self, db_client: object):
        self.db_client = db_client
        self.app_settings = get_settings()

    def get_session(self):
        """Return a new AsyncSession from the session factory (or the session itself)."""
        if callable(self.db_client):
            return self.db_client()
        return self.db_client
