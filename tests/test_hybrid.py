"""Synthetic unit tests: no Ollama, no assigned puzzles or answer key."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import hybrid
import llm
from answer import Answer

P = {"text": "Synthetic puzzle", "answer_format": "Return X."}
BASE = {"variables": {"X": [1, 3]}, "constraints": ["X == 2"]}


class HybridTests(unittest.TestCase):
    def test_valid_range_and_values(self):
        self.assertEqual(hybrid.validate_ir(BASE), [])
        self.assertEqual(hybrid.validate_ir({"variables": {"X": {"values": [1, 3]}}}), [])

    def test_invalid_domains(self):
        for domain in ([4, 1], [False, 3], [1], {"values": []}, {"values": [1.5]}, "1..3"):
            with self.subTest(domain=domain):
                self.assertTrue(hybrid.validate_ir({"variables": {"X": domain}}))

    def test_names_and_groups(self):
        self.assertTrue(hybrid.validate_ir({"variables": {"bad-name": [1, 3]}}))
        self.assertTrue(hybrid.validate_ir({"variables": {"X": [1, 3]}, "all_different": [["X", "Y"]]}))

    def test_unknown_and_bad_syntax(self):
        ir = {"variables": {"X": [1, 3]}, "constraints": ["Y == 2", "sum(X) == 2", "X = 2"]}
        self.assertEqual(len(hybrid.validate_ir(ir)), 3)

    def test_objective_validation(self):
        for objective in ({"increase": "X"}, {"maximize": "Y"}, {"minimize": "X", "maximize": "X"}):
            self.assertTrue(hybrid.validate_ir({"variables": {"X": [1, 3]}, "objective": objective}))

    def test_statuses(self):
        self.assertEqual(hybrid.run_solver(BASE)["status"], "unique")
        r = hybrid.run_solver({"variables": {"X": [1, 5]}})
        self.assertEqual(r["status"], "multiple")
        self.assertEqual(len(r["solutions"]), 2)
        self.assertEqual(hybrid.run_solver({"variables": {"X": [1, 3]}, "constraints": ["X > 3"]})["status"], "none")
        r = hybrid.run_solver({"variables": {"X": [1, 3]}, "objective": {"maximize": "2*X"}})
        self.assertEqual((r["status"], r["objective"]), ("optimal", 6))

    def test_retry_feedback(self):
        bad = {"variables": {"X": [3, 1]}}
        with patch.object(hybrid, "formalize", side_effect=[bad, BASE]) as form:
            with patch.object(hybrid, "present", return_value={"status": "unique", "solution": {"X": 2}}):
                r = hybrid.solve(P)
        self.assertEqual(form.call_count, 2)
        self.assertIn("lower bound", form.call_args.args[1])
        self.assertEqual(len(r["trace"]["attempts"]), 2)
        self.assertEqual(r["trace"]["solver"]["status"], "unique")

    def test_retry_llm_error(self):
        with patch.object(hybrid, "formalize", side_effect=[llm.LLMError("invalid JSON", "{"), BASE]):
            with patch.object(hybrid, "present", return_value={"status": "unique", "solution": {"X": 2}}):
                r = hybrid.solve(P)
        self.assertEqual(r["trace"]["attempts"][0]["raw_model_output"], "{")

    def test_retry_limit_and_trace(self):
        with patch.object(hybrid, "formalize", return_value={"variables": {"X": [9, 1]}}) as form:
            with self.assertRaises(hybrid.HybridError) as cm:
                hybrid.solve(P)
        self.assertEqual(form.call_count, 2)
        self.assertEqual(len(cm.exception.trace["attempts"]), 2)

    def test_present_uses_solver_status(self):
        with patch.object(llm, "ask_json", return_value=(Answer(status="multiple", solution={"X": 2}, objective=99), "")):
            ans = hybrid.present(P, BASE, hybrid.run_solver(BASE))
        self.assertEqual(ans["status"], "unique")
        self.assertIsNone(ans["objective"])

    def test_none_has_no_llm_presentation(self):
        with patch.object(llm, "ask_json") as ask:
            ans = hybrid.present(P, BASE, {"status": "none", "solutions": []})
        ask.assert_not_called()
        self.assertEqual(ans["solution"], {})

    def test_formalizer_prompt_formats(self):
        with patch.object(llm, "ask_json", return_value=(hybrid.IRModel(**BASE), "")) as ask:
            hybrid.formalize(P, "Fix bounds")
        prompt = ask.call_args.args[0]
        self.assertIn(P["answer_format"], prompt)
        self.assertIn("Fix bounds", prompt)


if __name__ == "__main__":
    unittest.main()
