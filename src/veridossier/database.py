"""Small MongoDB connection wrapper used by the API."""

from pymongo import MongoClient
from pymongo.errors import PyMongoError

from veridossier.settings import Settings


class MongoDatabase:
    """Own the MongoDB client and expose its connection status."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: MongoClient | None = None

    @property
    def database(self):
        """Return the configured database for future storage modules."""
        if self._client is None:
            raise RuntimeError("MongoDB is not connected")
        return self._client[self._settings.mongodb_database]

    def connect(self) -> None:
        """Create the client and attempt an initial connection."""
        self._client = MongoClient(
            self._settings.mongodb_uri,
            serverSelectionTimeoutMS=self._settings.mongodb_timeout_ms,
        )
        self.status()

    def status(self) -> str:
        """Return a stable value for API and UI health reporting."""
        if self._client is None:
            return "disconnected"
        try:
            # Ping can succeed before authentication is proven. Listing collections
            # confirms the configured credentials can access the VeriDossier database.
            self.database.list_collection_names()
        except PyMongoError:
            return "disconnected"
        return "connected"

    def close(self) -> None:
        """Close the client during application shutdown."""
        if self._client is not None:
            self._client.close()
