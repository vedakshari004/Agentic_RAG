"""Tests for Phase 6 (JWT Auth) and Phase 7 (Multi-User Isolation)."""
from __future__ import annotations

import pytest

from src.auth.models import UserStore
from src.auth.service import AuthService


@pytest.fixture
def auth(tmp_path):
    store = UserStore(db_path=str(tmp_path / "test_users.db"))
    return AuthService(store=store)


class TestRegistration:
    def test_register_creates_user(self, auth):
        user = auth.register("alice", "password123")
        assert user.username == "alice"
        assert user.id

    def test_register_hashes_password(self, auth):
        user = auth.register("bob", "secret123")
        assert user.hashed_password != "secret123"
        assert auth.verify_password("secret123", user.hashed_password)

    def test_register_duplicate_username_raises(self, auth):
        auth.register("carol", "password1")
        with pytest.raises(ValueError, match="already taken"):
            auth.register("carol", "password2")

    def test_register_short_password_raises(self, auth):
        with pytest.raises(ValueError, match="8 characters"):
            auth.register("dave", "short")

    def test_register_with_email(self, auth):
        user = auth.register("eve", "password123", email="eve@example.com")
        assert user.email == "eve@example.com"


class TestAuthentication:
    def test_authenticate_valid_credentials(self, auth):
        auth.register("frank", "mypassword1")
        user = auth.authenticate("frank", "mypassword1")
        assert user is not None
        assert user.username == "frank"

    def test_authenticate_wrong_password_returns_none(self, auth):
        auth.register("grace", "correcthorse")
        user = auth.authenticate("grace", "wrongpassword")
        assert user is None

    def test_authenticate_unknown_user_returns_none(self, auth):
        user = auth.authenticate("nobody", "whatever")
        assert user is None


class TestJWTTokens:
    def test_access_token_round_trip(self, auth):
        user = auth.register("heidi", "password123")
        token = auth.create_access_token(user.id, user.username)
        payload = auth.decode_access_token(token)
        assert payload is not None
        assert payload["sub"] == user.id
        assert payload["username"] == "heidi"

    def test_invalid_token_returns_none(self, auth):
        payload = auth.decode_access_token("not.a.valid.token")
        assert payload is None

    def test_tampered_token_returns_none(self, auth):
        user = auth.register("ivan", "password123")
        token = auth.create_access_token(user.id, user.username)
        tampered = token[:-5] + "XXXXX"
        assert auth.decode_access_token(tampered) is None


class TestRefreshTokens:
    def test_refresh_token_issues_new_access_token(self, auth):
        user = auth.register("judy", "password123")
        refresh_token, _ = auth.create_refresh_token(user.id)
        new_access = auth.refresh_access_token(refresh_token)
        assert new_access is not None
        payload = auth.decode_access_token(new_access)
        assert payload["sub"] == user.id

    def test_revoked_refresh_token_returns_none(self, auth):
        user = auth.register("karl", "password123")
        refresh_token, _ = auth.create_refresh_token(user.id)
        auth.logout(refresh_token)
        result = auth.refresh_access_token(refresh_token)
        assert result is None

    def test_logout_all_revokes_all_tokens(self, auth):
        user = auth.register("lena", "password123")
        t1, _ = auth.create_refresh_token(user.id)
        t2, _ = auth.create_refresh_token(user.id)
        auth.logout_all(user.id)
        assert auth.refresh_access_token(t1) is None
        assert auth.refresh_access_token(t2) is None


class TestMultiUserIsolation:
    def test_user_ids_are_unique(self, auth):
        u1 = auth.register("mike", "password123")
        u2 = auth.register("nina", "password123")
        assert u1.id != u2.id

    def test_vector_collection_namespaced_per_user(self):
        from src.retrievers.vector import VectorRetriever
        base = VectorRetriever()
        r1 = base.for_user("user-abc")
        r2 = base.for_user("user-xyz")
        assert r1.collection_name != r2.collection_name
        assert "user-abc" in r1.collection_name
        assert "user-xyz" in r2.collection_name

    def test_anonymous_user_returns_base_retriever(self):
        from src.retrievers.vector import VectorRetriever
        base = VectorRetriever()
        same = base.for_user("anonymous")
        assert same is base

    def test_memory_isolated_per_user(self):
        from src.memory.manager import MemoryManager
        mm = MemoryManager()
        mm.save_turn("user-a:default", "Q for user A", "Answer A")
        mm.save_turn("user-b:default", "Q for user B", "Answer B")
        ctx_a = mm.get_context("user-a:default")
        ctx_b = mm.get_context("user-b:default")
        assert "Answer A" in ctx_a and "Answer B" not in ctx_a
        assert "Answer B" in ctx_b and "Answer A" not in ctx_b
