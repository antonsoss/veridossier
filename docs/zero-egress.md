# Zero-egress boundary

The connected setup phase may download approved dependencies and model artifacts. The VeriDossier runtime must not require internet access.

Runtime requirements:

- No cloud AI, OCR, database, analytics, telemetry, font, or update service
- MongoDB bound to the local interface only
- Sensitive assets stored under Git-ignored runtime directories
- Pinned dependency and model versions with recorded checksums
- Automated outbound-network verification before a portfolio release

During Day 1 development, MongoDB is published only on the host loopback address so the host-run FastAPI server can connect. The fully isolated runtime network is added when all runtime services are containerized together.
