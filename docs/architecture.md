# Architecture

VeriDossier is a local modular monolith. PDF ingestion, retrieval, inference, citation validation, evaluation, and the user interface live in one repository and run within the same zero-egress environment.

MongoDB stores document metadata and page-aware passages. Raw PDFs remain in the local runtime directory. Retrieval supplies a bounded evidence packet to the local language model; the evidence layer validates every returned citation before an answer reaches the user.
