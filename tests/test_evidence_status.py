import json
import unittest
from evidence import build_evidence_index
from rag_evidence import MISSING_MESSAGE, generate_answer, validate_response

P = [{"chunk_id":"A-C000", "text":"Python is required.", "metadata":{"title":"Example"}}]


def raw_reply(payload):
    def chat(**kwargs):
        return {"message":{"content":json.dumps(payload)}, "done_reason":"stop"}
    return chat


class EvidenceStatusTests(unittest.TestCase):
    def test_paraphrased_abstention_accepted_with_explicit_status(self):
        payload = {"status":"insufficient_evidence", "answer":"The passage does not provide the exact monthly home-office allowance.", "evidence_ids":[]}
        result = generate_answer("Allowance?", P, chat_fn=raw_reply(payload))
        self.assertEqual(result.status, "insufficient_evidence")
        self.assertEqual(result.answer, MISSING_MESSAGE)
        self.assertEqual(result.evidence, [])
        self.assertIn(payload["answer"], result.diagnostics[0]["raw_output"])

    def test_other_missing_wording_accepted_with_explicit_status(self):
        payload = {"status":"insufficient_evidence", "answer":"Not stated in these passages.", "evidence_ids":[]}
        self.assertEqual(generate_answer("Question",P,chat_fn=raw_reply(payload)).status,"insufficient_evidence")

    def test_empty_ids_do_not_convert_factual_answer_to_abstention(self):
        payload = {"status":"answered","answer":"EUR 100 a month","evidence_ids":[]}
        self.assertEqual(generate_answer("Allowance?",P,chat_fn=raw_reply(payload)).status,"validation_failed")

    def test_missing_status_is_not_inferred(self):
        payload = {"answer":"Not stated.","evidence_ids":[]}
        self.assertEqual(generate_answer("Question",P,chat_fn=raw_reply(payload)).status,"validation_failed")

    def test_unknown_status_rejected(self):
        with self.assertRaises(ValueError):
            validate_response({"status":"maybe","answer":"Python","evidence_ids":["E001"]},build_evidence_index(P))

    def test_missing_information_with_selected_evidence_rejected(self):
        with self.assertRaises(ValueError):
            validate_response({"status":"insufficient_evidence","answer":"Not stated.","evidence_ids":["E001"]},build_evidence_index(P))

    def test_answered_with_missing_message_rejected(self):
        with self.assertRaises(ValueError):
            validate_response({"status":"answered","answer":MISSING_MESSAGE,"evidence_ids":["E001"]},build_evidence_index(P))

    def test_blank_explanation_rejected(self):
        with self.assertRaises(ValueError):
            validate_response({"status":"insufficient_evidence","answer":" ","evidence_ids":[]},build_evidence_index(P))

    def test_status_is_required_in_schema(self):
        calls=[]
        def chat(**kwargs):
            calls.append(kwargs)
            return raw_reply({"status":"answered","answer":"Python","evidence_ids":["E001"]})(**kwargs)
        result = generate_answer("Skill?",P,chat_fn=chat)
        self.assertEqual(result.status,"answered")
        schema = calls[0]["format"]
        self.assertIn("status",schema["required"])
        self.assertEqual(set(schema["properties"]["status"]["enum"]),{"answered","insufficient_evidence"})
        self.assertEqual(len(calls),1)

    def test_legacy_contract_with_evidence_not_accepted(self):
        payload={"answer":"Python","evidence_ids":["E001"]}
        self.assertEqual(generate_answer("Skill?",P,chat_fn=raw_reply(payload)).status,"validation_failed")

    def test_unknown_evidence_still_rejected(self):
        payload={"status":"answered","answer":"Python","evidence_ids":["E999"]}
        self.assertEqual(generate_answer("Skill?",P,chat_fn=raw_reply(payload)).status,"validation_failed")

    def test_duplicate_ids_still_deduplicated(self):
        payload={"status":"answered","answer":"Python","evidence_ids":["E001","E001"]}
        result=generate_answer("Skill?",P,chat_fn=raw_reply(payload))
        self.assertEqual(len(result.evidence),1)
        self.assertEqual(result.source_ids,["A-C000"])


if __name__ == "__main__":
    unittest.main()
