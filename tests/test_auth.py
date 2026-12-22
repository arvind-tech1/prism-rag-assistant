def test_register_login_and_me(client):
    response = client.post(
        "/api/v1/auth/register",
        json={"email": "Dev@Example.com", "password": "StrongPass123", "full_name": "Dev User"},
    )
    assert response.status_code == 201
    assert response.json()["email"] == "dev@example.com"
    assert response.json()["full_name"] == "Dev User"

    login = client.post("/api/v1/auth/login", json={"email": "dev@example.com", "password": "StrongPass123"})
    assert login.status_code == 200
    body = login.json()
    assert body["token_type"] == "bearer"
    assert body["expires_in"] > 0

    headers = {"Authorization": f"Bearer {body['access_token']}"}
    me = client.get("/api/v1/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["email"] == "dev@example.com"

    updated = client.patch("/api/v1/auth/me", json={"full_name": "Updated Name"}, headers=headers)
    assert updated.status_code == 200
    assert updated.json()["full_name"] == "Updated Name"


def test_duplicate_email_rejected(client):
    payload = {"email": "dev@example.com", "password": "StrongPass123"}
    assert client.post("/api/v1/auth/register", json=payload).status_code == 201
    assert client.post("/api/v1/auth/register", json=payload).status_code == 409


def test_invalid_login_and_bad_token_rejected(client):
    client.post("/api/v1/auth/register", json={"email": "u@example.com", "password": "StrongPass123"})
    bad_pw = client.post("/api/v1/auth/login", json={"email": "u@example.com", "password": "short"})
    assert bad_pw.status_code == 401

    bad_token = client.get("/api/v1/auth/me", headers={"Authorization": "Bearer invalid.jwt.token"})
    assert bad_token.status_code == 401
