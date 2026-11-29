"""Exercise the installed PaddleOCR worker with text and image-only PDF pages."""

from io import BytesIO

import pytest
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from veridossier.ingestion.pdf import PdfIngestionError, extract_pdf
from veridossier.settings import Settings


@pytest.fixture
def ocr_settings() -> Settings:
    settings = Settings()
    if not settings.ocr_model_dir.is_dir():
        pytest.skip("Prepare the local PaddleOCR models to run this test.")
    return settings


def test_text_only_pdf_uses_embedded_text_without_ocr_models(tmp_path) -> None:
    pdf = BytesIO()
    document = canvas.Canvas(pdf)
    sentences = ["Présentation du médicament.", "English text on the second page."]
    for sentence in sentences:
        document.drawString(60, 700, sentence)
        document.showPage()
    document.save()

    result = extract_pdf(
        pdf.getvalue(), file_name="text.pdf",
        settings=Settings(ocr_model_dir=tmp_path / "missing-models"),
    )

    assert [(page.page_number, page.text) for page in result.pages] == list(enumerate(sentences, start=1))


@pytest.mark.parametrize("with_selectable_header", [False, True])
def test_ocr_preserves_metadata_and_pages_for_mixed_pdf(
    ocr_settings: Settings, with_selectable_header: bool
) -> None:
    pdf = BytesIO()
    document = canvas.Canvas(pdf)
    document.setTitle("Mixed OCR document")
    document.setFont("Helvetica", 24)
    document.drawString(60, 700, "Recommended dose is 5 mg.")
    document.showPage()
    document.showPage()

    scan = Image.new("RGB", (1200, 300), "white")
    font = ImageFont.load_default(size=56)
    ImageDraw.Draw(scan).text((30, 90), "La dose est de 10 mg par jour.", font=font, fill="black")
    if with_selectable_header:
        document.drawString(60, 740, "Approved instructions")
    document.drawImage(ImageReader(scan), 60, 580, width=480, height=120)
    document.save()

    result = extract_pdf(pdf.getvalue(), file_name="fixture.pdf", settings=ocr_settings)

    assert result.title == "Mixed OCR document"
    assert result.page_count == 3
    assert [page.page_number for page in result.pages] == [1, 2, 3]
    assert "5 mg" in result.pages[0].text
    assert result.pages[1].text == ""
    assert "La dose est de 10 mg" in result.pages[2].text
    if with_selectable_header:
        assert "Approved instructions" in result.pages[2].text


def test_invalid_pdf_is_reported_as_unreadable(ocr_settings: Settings) -> None:
    with pytest.raises(PdfIngestionError, match="PDF could not be read"):
        extract_pdf(b"%PDF-1.7 invalid", file_name="invalid.pdf", settings=ocr_settings)
