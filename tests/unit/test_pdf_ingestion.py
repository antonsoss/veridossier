"""Tests for page-aware PDF cleaning and passage creation."""

from veridossier.ingestion.pdf import (
    ExtractedPage,
    WhitespacePassageTokenizer,
    clean_repeated_page_noise,
    create_passages,
)


def test_clean_repeated_page_noise_removes_shared_headers_and_footers() -> None:
    pages = [
        ExtractedPage(1, "Health Canada Guidance\nPage one evidence.\nVeriDossier footer"),
        ExtractedPage(2, "Health Canada Guidance\nPage two evidence.\nVeriDossier footer"),
        ExtractedPage(3, "Health Canada Guidance\nPage three evidence.\nVeriDossier footer"),
    ]

    cleaned_pages = clean_repeated_page_noise(pages)

    assert [page.page_number for page in cleaned_pages] == [1, 2, 3]
    assert "Health Canada Guidance" not in cleaned_pages[0].text
    assert "VeriDossier footer" not in cleaned_pages[1].text
    assert cleaned_pages[2].text == "Page three evidence."


def test_create_passages_keeps_passages_on_their_source_page() -> None:
    pages = [
        ExtractedPage(1, "First page paragraph one.\n\nFirst page paragraph two."),
        ExtractedPage(2, "Second page paragraph one.\n\nSecond page paragraph two."),
    ]

    passages = create_passages(
        pages,
        tokenizer=WhitespacePassageTokenizer(),
        max_tokens=4,
        overlap_tokens=1,
    )

    assert {passage.page_number for passage in passages} == {1, 2}
    assert passages[0].page_number == 1
    assert passages[0].passage_position == 1
    assert passages[-1].page_number == 2
    assert passages[-1].passage_position >= 1


def test_create_passages_overlaps_tokens_without_crossing_pages() -> None:
    passages = create_passages(
        [ExtractedPage(1, "one two three four five six seven")],
        tokenizer=WhitespacePassageTokenizer(),
        max_tokens=4,
        overlap_tokens=1,
    )

    assert [passage.passage_text for passage in passages] == [
        "one two three four",
        "four five six seven",
    ]


def test_create_passages_rejects_invalid_overlap() -> None:
    try:
        create_passages(
            [ExtractedPage(1, "one two")],
            tokenizer=WhitespacePassageTokenizer(),
            max_tokens=4,
            overlap_tokens=4,
        )
    except ValueError as exc:
        assert "smaller than max_tokens" in str(exc)
    else:
        raise AssertionError("Expected invalid overlap to raise ValueError.")
