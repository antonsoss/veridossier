"""Run PaddleOCR in a separate process with local model files."""

import argparse
import json
import os
from pathlib import Path
import socket
import sys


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


def recognize_pdf(pdf_bytes: bytes, model_dir: Path) -> dict:
    """Render one page at a time and return OCR text in PDF page order."""
    if any(not (model_dir / name / file).is_file() for name in MODEL_REVISIONS for file in MODEL_FILES):
        return {"error": "The local PaddleOCR models are missing. Follow the OCR setup in README.md."}

    import pypdfium2 as pdfium
    from paddleocr import PaddleOCR

    try:
        document = pdfium.PdfDocument(pdf_bytes, password="")
    except pdfium.PdfiumError:
        return {"error": "The uploaded PDF could not be read."}

    with document:
        ocr = PaddleOCR(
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
        pages = []
        for index in range(len(document)):
            page = document[index]
            try:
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
    result = recognize_pdf(sys.stdin.buffer.read(), args.models)
    args.output.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
