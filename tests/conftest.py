import os
import tempfile

_tmp = tempfile.mkdtemp()
os.environ.update(QDRANT_URL="local", QDRANT_PATH=os.path.join(_tmp, "q"),
                  COLLECTION="test_chunks", API_KEY="test-key",
                  UPLOAD_DIR=os.path.join(_tmp, "uploads"))

import pytest                              # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture(scope="session")
def client():
    from app.main import app
    with TestClient(app) as c:             # runs lifespan (model + collection)
        yield c
