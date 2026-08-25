"""Tests for local runtime privacy checks."""

from veridossier.security.zero_egress import (
    build_zero_egress_status,
    is_loopback_host,
    runtime_downloads_disabled,
    security_headers,
)
from veridossier.settings import Settings


def test_loopback_host_detection_accepts_only_local_hosts() -> None:
    assert is_loopback_host("127.0.0.1:8000") is True
    assert is_loopback_host("localhost") is True
    assert is_loopback_host("[::1]:8000") is True
    assert is_loopback_host("example.com") is False
    assert is_loopback_host("10.0.0.4") is False


def test_runtime_downloads_are_disabled_by_default() -> None:
    assert runtime_downloads_disabled(Settings()) is True


def test_zero_egress_status_summarizes_local_controls() -> None:
    status = build_zero_egress_status(
        settings=Settings(),
        mongodb_status="connected",
        document_hashes_recorded=True,
    )

    assert status["privacy_status"] == "verified"
    assert status["loopback_only"] is True
    assert status["mongodb_loopback"] is True
    assert status["runtime_downloads_disabled"] is True
    assert status["query_retention"] == "disabled"
    assert status["document_hashes_recorded"] is True


def test_security_headers_include_restrictive_content_security_policy() -> None:
    headers = security_headers()

    assert "Content-Security-Policy" in headers
    assert "default-src 'self'" in headers["Content-Security-Policy"]
    assert "connect-src 'self'" in headers["Content-Security-Policy"]
    assert headers["X-Frame-Options"] == "DENY"
