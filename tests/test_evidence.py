import json
import unittest
from html.parser import HTMLParser

from evidence import build_evidence_index, render_highlights, resolve_evidence, split_text_spans
from rag_evidence import MISSING_MESSAGE, generate_answer, validate_response

P = [{"chunk_id": "A-C000", "text": "Python is required. Salary is not stated.",
      "metadata": {"title": "Example", "source_id": "A"}, "distance": 0.2}]


def fake(payload, reason="stop"):
    if "evidence_ids" in payload:
        payload = {"status": "insufficient_evidence" if payload.get("answer") == MISSING_MESSAGE else "answered", **payload}
    def call(**kwargs):
        return {"message": {"content": json.dumps(payload)}, "done_reason": reason}
    return call


class TextReader(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.text = []
    def handle_data(self, data):
        self.text.append(data)


class SpanTests(unittest.TestCase):
    def test_exact_substrings(self):
        text = "  First sentence.\nSecond sentence; Third item.  "
        spans = split_text_spans(text)
        self.assertTrue(spans)
        for span in spans:
            self.assertEqual(span["text"], text[span["start"]:span["end"]])

    def test_all_words_preserved(self):
        text = " A first sentence.\nNext item; Another one. "
        spans = split_text_spans(text)
        self.assertEqual(" ".join(s["text"] for s in spans).split(), text.split())

    def test_blank_source(self):
        self.assertEqual(split_text_spans(" \n "), [])

    def test_nonstring_source_rejected(self):
        with self.assertRaises(ValueError): split_text_spans(None)

    def test_bad_word_limit_rejected(self):
        for value in [0, -1, True, 1.5]:
            with self.assertRaises(ValueError): split_text_spans("Text", value)

    def test_word_limit(self):
        text = " ".join(f"w{i}" for i in range(93))
        spans = split_text_spans(text)
        self.assertEqual([len(s["text"].split()) for s in spans], [40, 40, 13])

    def test_qualification_boundary_preserved(self):
        spans = split_text_spans("Minimum qualifications: Python. Preferred qualifications: SQL.")
        self.assertEqual(spans[0]["text"], "Minimum qualifications: Python.")
        self.assertEqual(spans[1]["text"], "Preferred qualifications: SQL.")

    def test_example_abbreviation_not_split_before_lowercase(self):
        text = "Experience with shell scripting (e.g. sed/awk)."
        self.assertEqual([s["text"] for s in split_text_spans(text)], [text])

    def test_stable_ids(self):
        self.assertEqual(build_evidence_index(P), build_evidence_index(P))
        self.assertEqual([s["evidence_id"] for s in build_evidence_index(P)], ["E001", "E002"])

    def test_ids_unique_across_passages(self):
        spans = build_evidence_index(P + [{**P[0], "chunk_id": "B-C000"}])
        self.assertEqual(len(spans), len({s["evidence_id"] for s in spans}))

    def test_duplicate_chunk_ids_rejected(self):
        with self.assertRaises(ValueError): build_evidence_index(P + P)

    def test_unknown_evidence_id_rejected(self):
        with self.assertRaises(ValueError): resolve_evidence(["E999"], build_evidence_index(P))

    def test_id_type_rejected(self):
        with self.assertRaises(ValueError): resolve_evidence([1], build_evidence_index(P))

    def test_reference_container_rejected(self):
        with self.assertRaises(ValueError): resolve_evidence("E001", build_evidence_index(P))

    def test_duplicate_selection_collapsed(self):
        self.assertEqual(len(resolve_evidence(["E001", "E001"], build_evidence_index(P))), 1)


class RenderingTests(unittest.TestCase):
    def test_only_selected_occurrence_marked(self):
        text = "Python is required. Python is required."
        span = split_text_spans(text)[1]
        output = render_highlights(text, [span])
        self.assertEqual(output.count("<mark "), 1)
        self.assertTrue(output.index("<mark ") > output.index("Python is required."))

    def test_no_selection_has_no_mark(self):
        self.assertNotIn("<mark", render_highlights("Python", []))

    def test_html_escaped(self):
        text = '<script>alert("x")</script> & <img src=x onerror=alert(1)>'
        span = {"start":0, "end":len(text), "text":text}
        output = render_highlights(text, [span])
        self.assertNotIn("<script>", output)
        self.assertNotIn("<img", output)
        self.assertIn("&lt;script&gt;", output)

    def test_roundtrip_preserves_unicode_and_whitespace(self):
        text = "  M.Sc. NLP\nPython & SQL; naïve <literal> text.  "
        spans = split_text_spans(text)
        output = render_highlights(text, spans[:1])
        reader = TextReader(); reader.feed(output)
        self.assertEqual("".join(reader.text), text)

    def test_invalid_offsets_rejected(self):
        with self.assertRaises(ValueError): render_highlights("Text", [{"start":0,"end":20,"text":"Text"}])

    def test_wrong_text_rejected(self):
        with self.assertRaises(ValueError): render_highlights("Python", [{"start":0,"end":6,"text":"Wrong!"}])

    def test_noninteger_offsets_rejected(self):
        with self.assertRaises(ValueError): render_highlights("Python", [{"start":False,"end":6,"text":"Python"}])

    def test_overlaps_merged(self):
        text = "abcdef"
        output = render_highlights(text, [{"start":0,"end":4,"text":"abcd"}, {"start":2,"end":6,"text":"cdef"}])
        self.assertEqual(output.count("<mark "), 1)


class GenerationTests(unittest.TestCase):
    def test_answer_has_source_and_exact_span(self):
        r = generate_answer("What skill?", P, chat_fn=fake({"answer":"Python", "evidence_ids":["E001"]}))
        self.assertEqual(r.status, "answered")
        self.assertEqual(r.source_ids, ["A-C000"])
        self.assertEqual(r.evidence[0]["text"], "Python is required.")

    def test_multiple_spans_supported(self):
        r = generate_answer("What is stated?", P, chat_fn=fake({"answer":"Python; no salary stated", "evidence_ids":["E001","E002"]}))
        self.assertEqual(len(r.evidence), 2)
        self.assertEqual(r.source_ids, ["A-C000"])

    def test_abstention_has_no_highlights(self):
        r = generate_answer("Who is manager?", P, chat_fn=fake({"answer":MISSING_MESSAGE,"evidence_ids":[]}))
        self.assertEqual((r.status,r.evidence), ("insufficient_evidence",[]))

    def test_no_context_skips_model(self):
        def forbidden(**kwargs): raise AssertionError("No model call expected")
        self.assertEqual(generate_answer("Question", [], chat_fn=forbidden).status,"no_context")

    def test_empty_question(self):
        self.assertEqual(generate_answer(" ",P).status,"invalid_input")

    def test_unknown_id_fails_without_remapping(self):
        r = generate_answer("Question",P,chat_fn=fake({"answer":"Python","evidence_ids":["E999"]}))
        self.assertEqual((r.status,r.evidence),("validation_failed",[]))

    def test_answer_without_evidence_rejected(self):
        with self.assertRaises(ValueError):
            validate_response({"status":"answered","answer":"Python","evidence_ids":[]}, build_evidence_index(P))

    def test_abstention_with_evidence_rejected(self):
        with self.assertRaises(ValueError):
            validate_response({"status":"insufficient_evidence","answer":MISSING_MESSAGE,"evidence_ids":["E001"]}, build_evidence_index(P))

    def test_old_chunk_id_contract_rejected(self):
        r = generate_answer("Question",P,chat_fn=fake({"answer":"Python","source_ids":["A-C000"]}))
        self.assertEqual(r.status,"validation_failed")

    def test_malformed_json(self):
        def invalid(**kwargs): return {"message":{"content":"oops"}}
        self.assertEqual(generate_answer("Question",P,chat_fn=invalid).status,"validation_failed")

    def test_service_error(self):
        def offline(**kwargs): raise ConnectionError("Offline")
        self.assertEqual(generate_answer("Question",P,chat_fn=offline).status,"service_error")

    def test_truncated_output_rejected(self):
        r=generate_answer("Question",P,chat_fn=fake({"answer":"Python","evidence_ids":["E001"]},"length"))
        self.assertEqual(r.status,"validation_failed")

    def test_single_call_and_same_model_options(self):
        calls=[]
        def chat(**kwargs):
            calls.append(kwargs)
            return fake({"answer":"Python","evidence_ids":["E001"]})(**kwargs)
        generate_answer("Question",P,chat_fn=chat)
        self.assertEqual(len(calls),1)
        self.assertEqual(calls[0]["options"],{"temperature":0,"num_ctx":4096,"num_predict":384})
        self.assertIn("E001", calls[0]["messages"][1]["content"])

    def test_semantic_support_not_guaranteed(self):
        r=generate_answer("Salary?",P,chat_fn=fake({"answer":"One million euros","evidence_ids":["E001"]}))
        self.assertEqual(r.status,"answered")
        self.assertEqual(r.evidence[0]["text"],"Python is required.")

    def test_invalid_source_preparation_no_model_call(self):
        r=generate_answer("Question",P+P)
        self.assertEqual((r.status,r.attempts),("validation_failed",0))


if __name__ == "__main__":
    unittest.main()
