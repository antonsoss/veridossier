"""Tests for deterministic local English/French PDF language detection."""

import pytest

from veridossier.ingestion.language import LanguageDetectionError, detect_document_language


def test_detects_english_regulatory_text_deterministically() -> None:
    pages = [
        """
        Product Monograph. Health Canada. Table of Contents.
        The product is indicated for patients when the expected benefit is greater than the risk.
        Warnings and precautions should be reviewed with your healthcare professional. The dose
        may be adjusted if the patient has an adverse reaction or if treatment is not tolerated.
        """
    ]

    first = detect_document_language(pages)
    second = detect_document_language(pages)

    assert first == second
    assert first.language == "en"
    assert 0.7 <= first.confidence <= 1


def test_detects_french_regulatory_text_with_accents() -> None:
    detection = detect_document_language(
        [
            """
            Monographie de produit. Santé Canada. Table des matières.
            Les mises en garde et précautions doivent être examinées avec votre professionnel de
            la santé. Le produit peut être utilisé pour le traitement des patients, mais la dose
            peut être modifiée si des effets indésirables sont observés pendant le traitement.
            """
        ]
    )

    assert detection.language == "fr"
    assert 0.7 <= detection.confidence <= 1


@pytest.mark.parametrize("pages", [[], [""], ["Metformin 500 mg"]])
def test_rejects_text_without_enough_language_evidence(pages: list[str]) -> None:
    with pytest.raises(LanguageDetectionError, match="extractable text|enough English or French"):
        detect_document_language(pages)


def test_rejects_ambiguous_bilingual_text() -> None:
    english = "the and of to in for with is are this that should may not from by when which"
    french = "le la les de des du et dans pour avec est sont ce cette que qui ne pas peut"

    with pytest.raises(LanguageDetectionError, match="ambiguous"):
        detect_document_language([f"{english}. {french}."])
