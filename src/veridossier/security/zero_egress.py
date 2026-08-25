"""Local runtime privacy checks for VeriDossier."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import shutil
import socket
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import Request

from veridossier.settings import Settings


CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "base-uri 'self'; "
    "object-src 'none'; "
    "frame-ancestors 'none'; "
    "form-action 'self'; "
    "img-src 'self' data:; "
    "font-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "script-src 'self'; "
    "connect-src 'self' http://127.0.0.1:* http://localhost:* "
    "ws://127.0.0.1:* ws://localhost:*"
)

LOCAL_HOST_NAMES = {"localhost", "testserver", "testclient"}
_ORIGINAL_SOCKET_CONNECT = None


def is_loopback_host(host: str | None) -> bool:
    """Return whether a host points to this machine only."""
    if not host:
        return False

    host_without_port = host.rsplit("@", 1)[-1].split("]", 1)[0].lstrip("[")
    if ":" in host_without_port and host_without_port.count(":") == 1:
        host_without_port = host_without_port.split(":", 1)[0]
    normalized = host_without_port.casefold().strip(".")

    if normalized in LOCAL_HOST_NAMES:
        return True

    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def is_loopback_request(request: Request) -> bool:
    """Return whether the incoming HTTP request is addressed to a loopback host."""
    host_header = request.headers.get("host")
    client_host = request.client.host if request.client else None
    return is_loopback_host(host_header) and is_loopback_host(client_host)


def runtime_downloads_disabled(settings: Settings) -> bool:
    """Return whether runtime model auto-download switches are off."""
    return not settings.embedding_model_auto_download and not settings.generation_model_auto_download


def install_loopback_socket_guard() -> None:
    """Block Python outbound sockets to non-loopback hosts for local-runtime mode."""
    global _ORIGINAL_SOCKET_CONNECT
    if _ORIGINAL_SOCKET_CONNECT is not None:
        return

    _ORIGINAL_SOCKET_CONNECT = socket.socket.connect

    def guarded_connect(socket_instance, address):
        if isinstance(address, tuple) and address:
            host = str(address[0])
            if not is_loopback_host(host):
                raise OSError(f"External network connection blocked by VeriDossier zero-egress guard: {host}")
        return _ORIGINAL_SOCKET_CONNECT(socket_instance, address)

    socket.socket.connect = guarded_connect


def approved_model_checksums(settings: Settings) -> dict[str, str | None]:
    """Return recorded model checksums from config or the local manifest."""
    manifest = _read_checksum_manifest(settings.model_checksum_manifest_path)
    return {
        "embedding": settings.embedding_model_checksum
        or _manifest_checksum(manifest, settings.embedding_model_name),
        "generation": settings.generation_model_checksum
        or _generation_file_checksum(settings)
        or _manifest_checksum(manifest, settings.generation_model_ref),
    }


def build_zero_egress_status(
    *,
    settings: Settings,
    mongodb_status: str,
    document_hashes_recorded: bool,
) -> dict[str, Any]:
    """Build the privacy status returned by the API and shown in Angular."""
    mongo_host = urlparse(settings.mongodb_uri).hostname
    mongodb_loopback = is_loopback_host(mongo_host)
    checksums = approved_model_checksums(settings)
    checksums_recorded = bool(checksums["embedding"] or checksums["generation"])
    downloads_disabled = runtime_downloads_disabled(settings)
    llama_command_available = _llama_command_available(settings.llama_command)

    verified = all(
        [
            settings.zero_egress,
            settings.enforce_loopback_only,
            mongodb_status == "connected",
            mongodb_loopback,
            downloads_disabled,
            not settings.retain_query_text,
            document_hashes_recorded,
        ]
    )

    return {
        "privacy_status": "verified" if verified else "attention_needed",
        "loopback_only": settings.enforce_loopback_only,
        "mongodb_loopback": mongodb_loopback,
        "runtime_downloads_disabled": downloads_disabled,
        "query_retention": "enabled" if settings.retain_query_text else "disabled",
        "assets_local": True,
        "allowed_runtime_connections": ["127.0.0.1", "localhost", "local MongoDB", "local llama.cpp"],
        "embedding_model": settings.embedding_model_name,
        "generation_model": settings.generation_model_ref,
        "llama_command_available": llama_command_available,
        "model_checksums_recorded": checksums_recorded,
        "model_checksums": checksums,
        "document_hashes_recorded": document_hashes_recorded,
    }


def security_headers() -> dict[str, str]:
    """Return restrictive headers for API and packaged frontend responses."""
    return {
        "Content-Security-Policy": CONTENT_SECURITY_POLICY,
        "Referrer-Policy": "no-referrer",
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    }


def _read_checksum_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _manifest_checksum(manifest: dict[str, Any], label: str) -> str | None:
    entries = manifest.get("models", {})
    if not isinstance(entries, dict):
        return None
    value = entries.get(label)
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        checksum = value.get("sha256")
        return checksum if isinstance(checksum, str) else None
    return None


def _generation_file_checksum(settings: Settings) -> str | None:
    model_path = settings.generation_model_path
    if model_path is None or not model_path.exists() or not model_path.is_file():
        return None

    digest = hashlib.sha256()
    with model_path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _llama_command_available(command: str) -> bool:
    executable = command.split()[0]
    return shutil.which(executable) is not None or Path(executable).exists()
