"""
Unit and integration tests for frontend URL normalization and environment configuration.
Verifies:
- Default fallback resolution to https://retainai-backend-ug3l.onrender.com.
- Expansion of Render hostnames/slugs to complete .onrender.com HTTPS URLs.
- Mapping of generic blueprint service names ('retainai-backend') to active backend URL.
- Preservation of localhost and local IP development endpoints.
- Environment variable overrides and fallback behavior.
"""
import os
import pytest
from ui import DEFAULT_FALLBACK_API_URL, normalize_api_url


class TestNormalizeApiUrl:
    """Tests for normalize_api_url logic."""

    def test_fallback_when_none(self):
        assert normalize_api_url(None) == DEFAULT_FALLBACK_API_URL

    def test_fallback_when_empty_string(self):
        assert normalize_api_url("") == DEFAULT_FALLBACK_API_URL

    def test_fallback_when_whitespace(self):
        assert normalize_api_url("   \n\t  ") == DEFAULT_FALLBACK_API_URL

    def test_fallback_when_generic_service_name(self):
        assert normalize_api_url("retainai-backend") == DEFAULT_FALLBACK_API_URL
        assert normalize_api_url("https://retainai-backend") == DEFAULT_FALLBACK_API_URL
        assert normalize_api_url("retainai-backend.onrender.com") == DEFAULT_FALLBACK_API_URL

    def test_slug_expanded_to_full_onrender_domain(self):
        # A Render slug without dot should be expanded with .onrender.com and https://
        assert normalize_api_url("retainai-backend-ug3l") == "https://retainai-backend-ug3l.onrender.com"
        assert normalize_api_url("https://retainai-backend-ug3l") == "https://retainai-backend-ug3l.onrender.com"

    def test_full_onrender_url_preserved(self):
        assert (
            normalize_api_url("https://retainai-backend-ug3l.onrender.com")
            == "https://retainai-backend-ug3l.onrender.com"
        )
        assert (
            normalize_api_url("https://retainai-backend-ug3l.onrender.com/")
            == "https://retainai-backend-ug3l.onrender.com"
        )

    def test_bare_onrender_domain_gets_https(self):
        assert (
            normalize_api_url("retainai-backend-ug3l.onrender.com")
            == "https://retainai-backend-ug3l.onrender.com"
        )

    def test_http_onrender_upgraded_to_https(self):
        assert (
            normalize_api_url("http://retainai-backend-ug3l.onrender.com")
            == "https://retainai-backend-ug3l.onrender.com"
        )

    def test_arbitrary_slug_expanded(self):
        assert normalize_api_url("custom-backend-ab12") == "https://custom-backend-ab12.onrender.com"

    def test_localhost_preserved(self):
        assert normalize_api_url("http://localhost:8000") == "http://localhost:8000"
        assert normalize_api_url("localhost:8000") == "http://localhost:8000"
        assert normalize_api_url("http://127.0.0.1:8000/") == "http://127.0.0.1:8000"
        assert normalize_api_url("127.0.0.1:8000") == "http://127.0.0.1:8000"

    def test_custom_fqdn_gets_https(self):
        assert normalize_api_url("api.example.com") == "https://api.example.com"
        assert normalize_api_url("https://api.example.com/subpath") == "https://api.example.com"


class TestEnvironmentConfiguration:
    """Tests for environment variable resolution."""

    def test_fallback_constant_matches_expected_render_backend(self):
        assert DEFAULT_FALLBACK_API_URL == "https://retainai-backend-ug3l.onrender.com"

    def test_missing_env_resolves_to_fallback(self, monkeypatch):
        monkeypatch.delenv("API_URL", raising=False)
        resolved = normalize_api_url(os.environ.get("API_URL"))
        assert resolved == "https://retainai-backend-ug3l.onrender.com"

    def test_env_with_slug_resolves_to_full_https(self, monkeypatch):
        monkeypatch.setenv("API_URL", "retainai-backend-ug3l")
        resolved = normalize_api_url(os.environ.get("API_URL"))
        assert resolved == "https://retainai-backend-ug3l.onrender.com"

    def test_env_with_full_url(self, monkeypatch):
        monkeypatch.setenv("API_URL", "https://retainai-backend-ug3l.onrender.com")
        resolved = normalize_api_url(os.environ.get("API_URL"))
        assert resolved == "https://retainai-backend-ug3l.onrender.com"

    def test_env_with_localhost(self, monkeypatch):
        monkeypatch.setenv("API_URL", "http://localhost:8000")
        resolved = normalize_api_url(os.environ.get("API_URL"))
        assert resolved == "http://localhost:8000"
