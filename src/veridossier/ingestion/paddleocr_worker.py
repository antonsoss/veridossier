"""Run PaddleOCR in a separate process with local model files."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import socket
import sys
from typing import TextIO


DETECTOR = "PP-OCRv5_mobile_det"
RECOGNIZER = "latin_PP-OCRv5_mobile_rec"
MODEL_REVISIONS = {
    DETECTOR: "0d63e78e2b680928f6b1747d76a08db6e645efb7",
    RECOGNIZER: "97f79cf9c9a51bbefd0892606bf91cc9ddceb4a1",
}
MODEL_FILES = ("inference.json", "inference.pdiparams", "inference.yml")
PAGE_MAX_PIXELS_PER_SIDE = 2500


def prepare_models(model_dir: Path) -> None:
    """Download the pinned PaddlePaddle models during connected setup."""
    from huggingface_hub import snapshot_download

    for name, revision in MODEL_REVISIONS.items():
        snapshot_download(
            repo_id=f"PaddlePaddle/{name}",
            revision=revision,
            local_dir=model_dir / name,
            allow_patterns=MODEL_FILES,
            token=False,
        )


def _block_network(event: str, args: tuple) -> None:
    if event == "socket.__new__" and args[1] in (socket.AF_INET, socket.AF_INET6):
        raise OSError("Network sockets are disabled during PaddleOCR ingestion.")
    if event in {"socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr", "socket.getnameinfo"}:
        raise OSError("DNS lookups are disabled during PaddleOCR ingestion.")


def _embedded_page_text(page) -> str | None:
    """Return usable text or a blank page, or request OCR for the visible page."""
    import pypdfium2 as pdfium

    try:
        if next(page.get_objects(), None) is None:
            return ""
        # A selectable header can share a page with a scanned table or diagram.
        if next(page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE]), None) is not None:
            return None
        text_page = page.get_textpage()
        try:
            text = text_page.get_text_bounded(errors="replace")
        finally:
            text_page.close()
    except pdfium.PdfiumError:
        return None
    if "\ufffd" in text or not any(char.isalnum() for char in text):
        return None
    return text


def _load_ocr(model_dir: Path):
    from paddleocr import PaddleOCR

    return PaddleOCR(
        text_detection_model_name=DETECTOR,
        text_detection_model_dir=str(model_dir / DETECTOR),
        text_recognition_model_name=RECOGNIZER,
        text_recognition_model_dir=str(model_dir / RECOGNIZER),
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        text_det_limit_type="max",
        text_det_limit_side_len=PAGE_MAX_PIXELS_PER_SIDE,
        device="cpu",
        enable_mkldnn=False,
        cpu_threads=4,
    )


def recognize_pdf(pdf_bytes: bytes, model_dir: Path, progress: TextIO | None = None) -> dict:
    """Extract text and OCR mixed or scanned pages, preserving PDF page order."""
    import pypdfium2 as pdfium

    try:
        document = pdfium.PdfDocument(pdf_bytes, password="")
    except pdfium.PdfiumError:
        return {"error": "The uploaded PDF could not be read."}

    with document:
        ocr = None
        pages = []
        for index in range(len(document)):
            page = document[index]
            try:
                text = _embedded_page_text(page)
                if progress is not None:
                    action = "Running PaddleOCR on" if text is None else "Reading embedded text on"
                    if text == "":
                        action = "Preserving blank"
                    print(json.dumps([index + 1, len(document), action]), file=progress, flush=True)
                if text is not None:
                    pages.append(text)
                    continue
                if ocr is None:
                    if any(
                        not (model_dir / name / filename).is_file()
                        for name in MODEL_REVISIONS for filename in MODEL_FILES
                    ):
                        return {"error": "The local PaddleOCR models are missing. Follow the OCR setup in README.md."}
                    ocr = _load_ocr(model_dir)
                scale = min(3.0, PAGE_MAX_PIXELS_PER_SIDE / max(page.get_size()))
                bitmap = page.render(scale=scale, force_bitmap_format=pdfium.raw.FPDFBitmap_BGR)
                try:
                    (result,) = ocr.predict(bitmap.to_numpy())
                    pages.append("\n".join(result["rec_texts"]))
                finally:
                    bitmap.close()
            finally:
                page.close()
        return {"title": document.get_metadata_value("Title"), "pages": pages}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models/paddleocr"))
    parser.add_argument("--progress", type=Path, help="Append page progress to this local file.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true", help="Download OCR models for offline use.")
    mode.add_argument("--output", type=Path, help="Read a PDF from stdin and write the OCR result here.")
    args = parser.parse_args()

    if args.prepare:
        prepare_models(args.models)
        return

    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "1"
    os.environ["PADDLE_PDX_CACHE_HOME"] = str(args.output.parent / "paddlex")
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.addaudithook(_block_network)
    with (args.progress.open("a", encoding="utf-8") if args.progress else nullcontext()) as progress:
        result = recognize_pdf(sys.stdin.buffer.read(), args.models, progress)
    args.output.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
