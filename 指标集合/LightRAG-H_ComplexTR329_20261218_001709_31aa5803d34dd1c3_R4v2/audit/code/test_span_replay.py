"""Offline parser checks using synthetic questions and visible output only."""
import unittest

from .evaluate import extract


class SpanTests(unittest.TestCase):
    def test_extract(self):
        employer = "Which employer did Alex work for in May 2000?"
        cases = [
            (
                employer,
                "Alex worked for **North Labs** in May 2000. She moved later.\n\n### References\n- [1] South Park",
                "North Labs",
            ),
            (
                employer,
                "## Answer\n\nAlex worked at the **City Archive** in 1999.\n### References:\n[1] Source",
                "City Archive",
            ),
            (
                employer,
                "Answer: Other.\nFinal Answer: **North Labs**.\nExplanation: Other.",
                "North Labs",
            ),
            (employer, "Answer: West.\nAnswer: East.", "UNPARSED"),
            (employer, "He worked for West. He worked for East.", "UNPARSED"),
            (employer, "Alex worked for West. Thus, the employer was East.", "East"),
            (employer, "He possibly worked for West or East.", "UNPARSED"),
            (employer, "I cannot determine this. Alex worked at West in 1990.", "REFUSAL"),
            (employer, "### References\n- [1] West", "UNPARSED"),
            (
                "Where was Jo educated?",
                "Jo studied law at the **École du Nord** in 2008, where she graduated.",
                "École du Nord",
            ),
            (
                "Which teams did Jo play for?",
                "Teams:\n- **West**\n- **East**\n### References\n* [1] East",
                "- **West**\n- **East**",
            ),
            (
                "Which political parties did Ada belong to?",
                "Ada was a member of Parliament. She belonged to the Union Party.",
                "Union Party",
            ),
        ]
        for question, raw, expected in cases:
            with self.subTest(raw=raw):
                row = extract(question, raw)
                if expected in {"REFUSAL", "UNPARSED"}:
                    self.assertEqual(
                        (row["status"], row["start"], row["end"], row["final_answer"]),
                        (expected, None, None, ""),
                    )
                else:
                    self.assertEqual(row["status"], "PARSED")
                    self.assertEqual(row["final_answer"], expected)
                    self.assertEqual(raw[row["start"] : row["end"]], expected)
