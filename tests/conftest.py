import pytest

from app import create_app


@pytest.fixture(scope="session")
def app():
    return create_app({"TESTING": True})


@pytest.fixture(scope="session")
def model(app):
    return app.extensions["bike_model"]


@pytest.fixture
def client(app):
    return app.test_client()
