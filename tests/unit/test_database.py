"""Tests for MongoDB connection status reporting."""

from pymongo.errors import OperationFailure

from veridossier.database import MongoDatabase
from veridossier.settings import Settings


class FakeClient:
    def __init__(self, database):
        self.database = database

    def __getitem__(self, name):
        return self.database


class AccessibleDatabase:
    def list_collection_names(self):
        return ["documents"]


class AuthenticationFailedDatabase:
    def list_collection_names(self):
        raise OperationFailure("Authentication failed.")


def test_database_status_reports_connected_when_configured_database_is_accessible() -> None:
    database = MongoDatabase(Settings())
    database._client = FakeClient(AccessibleDatabase())

    assert database.status() == "connected"


def test_database_status_reports_disconnected_when_authentication_fails() -> None:
    database = MongoDatabase(Settings())
    database._client = FakeClient(AuthenticationFailedDatabase())

    assert database.status() == "disconnected"
