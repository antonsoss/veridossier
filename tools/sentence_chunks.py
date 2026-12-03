"""Page-bounded English and French sentence chunks for the RAG study."""

from functools import lru_cache

from pysbd import Segmenter


@lru_cache
def segmenter(language):
    return Segmenter(language=language, clean=False, char_span=True)


def sentence_chunks(text, language, tokenizer, limit=300, overlap=60):
    """Pack whole sentences. Split only sentences that exceed the token limit."""
    if not 0 <= overlap < limit:
        raise ValueError("Overlap must be smaller than the token limit.")

    def size(span):
        return len(tokenizer.offset_mapping(text[span[0] : span[1]]))

    def pack(sentences):
        group = []
        for span in sentences:
            if group and size((group[0][0], span[1])) > limit:
                yield text[group[0][0] : group[-1][1]].strip()
                while group and (
                    size((group[0][0], group[-1][1])) > overlap
                    or size((group[0][0], span[1])) > limit
                ):
                    group.pop(0)
            group.append(span)
        if group:
            yield text[group[0][0] : group[-1][1]].strip()

    normal = []
    for sentence in segmenter(language).segment(text):
        offsets = tokenizer.offset_mapping(sentence.sent)
        if not offsets:
            continue
        if len(offsets) <= limit:
            normal.append((sentence.start, sentence.end))
            continue
        yield from pack(normal)
        normal = []
        start = 0
        while start < len(offsets):
            end = min(start + limit, len(offsets))
            # A slice starting inside a word may tokenize differently on its own.
            while (
                end > start + 1
                and len(
                    tokenizer.offset_mapping(
                        sentence.sent[offsets[start][0] : offsets[end - 1][1]]
                    )
                )
                > limit
            ):
                end -= 1
            yield sentence.sent[offsets[start][0] : offsets[end - 1][1]].strip()
            if end == len(offsets):
                break
            start = max(start + 1, end - overlap)
    yield from pack(normal)
