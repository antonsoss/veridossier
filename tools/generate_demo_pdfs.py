"""Generate synthetic PDFs for local VeriDossier ingestion demos."""

import argparse
from pathlib import Path
import textwrap

try:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas
except ImportError as exc:
    raise SystemExit("Install the dev dependency reportlab to generate demo PDFs.") from exc


DOCUMENTS = [
    (
        "health-canada-stability-guidance.pdf",
        "Health Canada",
        "Stability Guidance for Biologic Products",
        [
            "Sponsors should maintain stability evidence for the proposed storage conditions.",
            "Accelerated studies may support risk assessment but do not replace long-term data.",
            "Labels should identify storage temperature, container closure, and expiry conditions.",
        ],
    ),
    (
        "fda-labeling-safety-update.pdf",
        "FDA",
        "Labeling Safety Update",
        [
            "Safety updates should describe clinically meaningful changes in known risks.",
            "Patient-facing materials should remain consistent with the approved label.",
            "Post-market signal reviews should be documented with traceable rationale.",
        ],
    ),
    (
        "ema-quality-variation-note.pdf",
        "EMA",
        "Quality Variation Note",
        [
            "Quality variations should include the proposed change and its supporting data.",
            "Manufacturing process changes should include comparability evidence.",
            "Risk controls should be proportionate to product complexity and patient impact.",
        ],
    ),
    (
        "health-canada-clinical-evidence.pdf",
        "Health Canada",
        "Clinical Evidence Summary",
        [
            "Clinical summaries should explain population selection and endpoint relevance.",
            "Missing data assumptions should be stated alongside sensitivity analyses.",
            "Benefit-risk conclusions should link back to submitted evidence tables.",
        ],
    ),
    (
        "ema-pharmacovigilance-process.pdf",
        "EMA",
        "Pharmacovigilance Process Note",
        [
            "Signal validation should document source, seriousness, and expectedness.",
            "Periodic reports should summarize emerging safety information.",
            "Corrective actions should identify ownership and completion evidence.",
        ],
    ),
]


def main() -> None:
    output_dir = parse_args().output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    for file_name, agency, title, pages in DOCUMENTS:
        create_pdf(output_dir / file_name, agency=agency, title=title, pages=pages)
    print(f"Generated {len(DOCUMENTS)} demo PDFs in {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runtime_data/demo_pdfs"),
        help="Directory where synthetic PDFs will be written.",
    )
    return parser.parse_args()


def create_pdf(path: Path, *, agency: str, title: str, pages: list[str]) -> None:
    document = canvas.Canvas(str(path), pagesize=letter)
    document.setTitle(title)

    for page_number, body in enumerate(pages, start=1):
        draw_page(document, agency=agency, title=title, body=body, page_number=page_number)
        document.showPage()

    document.save()


def draw_page(document: canvas.Canvas, *, agency: str, title: str, body: str, page_number: int) -> None:
    width, height = letter
    margin = 72
    y = height - margin

    document.setFont("Helvetica-Bold", 12)
    document.drawString(margin, y, agency)
    y -= 28

    document.setFont("Helvetica-Bold", 18)
    document.drawString(margin, y, title)
    y -= 42

    document.setFont("Helvetica", 11)
    paragraphs = [
        body,
        "This synthetic page exists only for local VeriDossier MVP testing.",
        f"Evidence reference: {agency} example page {page_number}.",
    ]
    for paragraph in paragraphs:
        for line in textwrap.wrap(paragraph, width=82):
            document.drawString(margin, y, line)
            y -= 16
        y -= 10

    document.setFont("Helvetica", 9)
    document.drawRightString(width - margin, margin / 2, f"Page {page_number}")


if __name__ == "__main__":
    main()
