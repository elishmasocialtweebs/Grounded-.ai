import pytest
from fastapi.testclient import TestClient

from smem.api import create_app
from smem.config import Settings
from smem.db import Database
from smem.extract import ExtractionError, RuleExtractor


class BrokenExtractor:
    """Stands in for a model that is down."""

    name = "llm"

    def extract(self, text, subject="user"):
        raise ExtractionError("model call failed: ConnectError")


@pytest.fixture()
def db():
    d = Database(":memory:")
    yield d
    d.close()


@pytest.fixture()
def settings():
    return Settings(db_path=":memory:", anthropic_api_key="", admin_key="admin-secret", embeddings="none")


@pytest.fixture()
def client(db, settings):
    return TestClient(create_app(settings, db, RuleExtractor()))


@pytest.fixture()
def tenant_a(db):
    return db.create_tenant("A")


@pytest.fixture()
def tenant_b(db):
    return db.create_tenant("B")


def auth(key: str) -> dict:
    return {"Authorization": f"Bearer {key}"}
