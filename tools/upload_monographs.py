"""Import the study monographs into the running VeriDossier Library."""

import requests

if __package__:
    from .bilingual_study import PDFS, editions, restore_pdfs
else:  # Also allow python tools/upload_monographs.py.
    from bilingual_study import PDFS, editions, restore_pdfs


DOCUMENTS_URL = "http://127.0.0.1:8000/api/documents"
AGENCY = "Health Canada"


def upload(api, edition):
    filename = edition["filename"]
    params = {
        "filename": filename,
        "agency": AGENCY,
        "version_date": edition["revision_date"],
        "source_url": edition["pdf_url"],
    }
    with (PDFS / filename).open("rb") as pdf:
        response = api.post(
            DOCUMENTS_URL, params=params, data=pdf,
            headers={"Content-Type": "application/pdf"}, timeout=(5, 900),
        )
    if response.status_code == 409:
        detail = response.json()["detail"]
        if isinstance(detail, dict) and detail.get("code") == "duplicate_document":
            return detail["document"], False
    response.raise_for_status()
    return response.json(), True


def main():
    uploaded = skipped = 0
    with requests.Session() as api:
        library = api.get(DOCUMENTS_URL, timeout=10)
        library.raise_for_status()
        existing = {doc["sha256_hash"]: doc for doc in library.json()}
        restore_pdfs()  # Fetch missing editions and verify every local PDF's SHA-256.
        for edition in editions().values():
            filename = edition["filename"]
            doc = existing.get(edition["sha256"])
            created = False
            if doc is None:
                print(f"Uploading {filename}...", flush=True)
                doc, created = upload(api, edition)

            expected = {
                "sha256_hash": edition["sha256"],
                "agency": AGENCY,
                "version_date": edition["revision_date"],
                "original_source_url": edition["pdf_url"],
                "language": edition["language"],
                "page_count": int(edition["page_count"]),
                "ingestion_status": "ingested",
            }
            for field, value in expected.items():
                if doc.get(field) != value:
                    raise ValueError(f"{filename}: saved {field} is {doc.get(field)!r}, expected {value!r}")
            if not doc["passage_count"]:
                raise ValueError(f"{filename}: the Library returned no searchable passages")
            if created:
                uploaded += 1
            else:
                skipped += 1
                print(f"Already in Library: {filename}")
    print(f"Verified {uploaded + skipped} monographs. Uploaded {uploaded}, already in Library {skipped}.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Import stopped: {exc}") from exc
