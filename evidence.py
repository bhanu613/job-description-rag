import html
import re

BOUNDARY = re.compile(
    r"\n+|(?<=[.!?;])\s+(?=[A-Z0-9])|"
    r"(?=\b(?:Minimum qualifications|Preferred qualifications|Responsibilities|About the job)\b)"
)


def split_text_spans(text, max_words=40):
    if not isinstance(text, str):
        raise ValueError("Passage text must be a string.")
    if type(max_words) is not int or max_words < 1:
        raise ValueError("max_words must be a positive integer.")
    boundaries = sorted({0, len(text)} | {m.start() for m in BOUNDARY.finditer(text)}
                        | {m.end() for m in BOUNDARY.finditer(text)})
    spans = []
    for left, right in zip(boundaries, boundaries[1:]):
        words = list(re.finditer(r"\S+", text[left:right]))
        for offset in range(0, len(words), max_words):
            batch = words[offset:offset + max_words]
            start = left + batch[0].start()
            end = left + batch[-1].end()
            spans.append({"start": start, "end": end, "text": text[start:end]})
    return spans


def build_evidence_index(passages):
    evidence, seen = [], set()
    for passage in passages:
        chunk_id = passage["chunk_id"]
        if not isinstance(chunk_id, str) or not chunk_id:
            raise ValueError("Passages need nonempty chunk IDs.")
        if chunk_id in seen:
            raise ValueError("Duplicate chunk ID in supplied passages.")
        seen.add(chunk_id)
        for span in split_text_spans(passage["text"]):
            evidence.append({
                "evidence_id": f"E{len(evidence) + 1:03d}",
                "chunk_id": chunk_id, **span,
            })
    return evidence


def resolve_evidence(evidence_ids, evidence_index):
    if not isinstance(evidence_ids, list):
        raise ValueError("evidence_ids must be a list.")
    by_id = {span["evidence_id"]: span for span in evidence_index}
    selected, seen = [], set()
    for evidence_id in evidence_ids:
        if not isinstance(evidence_id, str) or evidence_id not in by_id:
            raise ValueError(f"Unknown evidence ID: {evidence_id!r}")
        if evidence_id not in seen:
            selected.append(dict(by_id[evidence_id]))
            seen.add(evidence_id)
    return selected


def render_highlights(text, selected_spans):
    if not isinstance(text, str):
        raise ValueError("Source text must be a string.")
    intervals = []
    for span in selected_spans:
        start, end = span["start"], span["end"]
        if type(start) is not int or type(end) is not int:
            raise ValueError("Evidence offsets must be integers.")
        if not (0 <= start < end <= len(text)):
            raise ValueError("Evidence offsets are outside the source.")
        if span["text"] != text[start:end]:
            raise ValueError("Evidence text does not match source offsets.")
        intervals.append((start, end))
    merged = []
    for start, end in sorted(set(intervals)):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    parts, cursor = [], 0
    for start, end in merged:
        parts.append(html.escape(text[cursor:start]))
        parts.append(
            '<mark style="background-color:#fff2a8;color:#202124;'
            'padding:0 2px;border-radius:2px;">'
            + html.escape(text[start:end]) + '</mark>'
        )
        cursor = end
    parts.append(html.escape(text[cursor:]))
    return (
        '<div style="white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.6;">'
        + ''.join(parts) + '</div>'
    )
