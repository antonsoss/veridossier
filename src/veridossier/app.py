"""Command-line entry point for the VeriDossier API."""

import uvicorn

from veridossier.settings import get_settings


def main() -> None:
    """Start the local API server."""
    settings = get_settings()
    uvicorn.run(
        "veridossier.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
    )


if __name__ == "__main__":
    main()
