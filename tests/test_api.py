H = {"X-API-Key": "test-key"}
POLICY = b"LEAVE POLICY\n\nEmployees receive 24 days of paid annual leave every year.\n\nSick leave needs a certificate after two days.\n"


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_search_requires_api_key(client):
    assert client.post("/search", json={"query": "leave"}).status_code == 401
    assert client.post("/search", json={"query": "leave"}, headers={"X-API-Key": "bad"}).status_code == 401


def test_search_validates_top_k(client):
    for k in (0, 21):
        assert client.post("/search", json={"query": "leave", "top_k": k}, headers=H).status_code == 422


def test_upload_rejects_unsupported_type(client):
    r = client.post("/documents", files={"file": ("x.exe", b"abc")}, headers=H)
    assert r.status_code == 415


def test_upload_then_search_finds_document(client):
    r = client.post("/documents", files={"file": ("leave_policy.txt", POLICY)}, headers=H)
    assert r.status_code == 201 and r.json()["chunks"] >= 1
    r = client.post("/search", json={"query": "how many vacation days", "top_k": 3}, headers=H)
    assert r.status_code == 200
    body = r.json()
    assert body["results"][0]["source"] == "leave_policy.txt"
    assert {"source", "page", "section", "score", "text"} <= body["results"][0].keys()


def test_doc_type_filter(client):
    r = client.post("/search", json={"query": "leave", "doc_type": "DOCX"}, headers=H)
    assert r.status_code == 200 and r.json()["results"] == []
