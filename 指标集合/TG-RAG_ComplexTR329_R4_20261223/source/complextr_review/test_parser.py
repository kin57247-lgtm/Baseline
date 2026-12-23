import unittest
from .parser_v2 import parse


class TestBlind(unittest.TestCase):
    def test_spans(self):
        for q, t, v in [
            (
                "Who was the head coach of Club A?",
                "Tables contain no information. Based on historical records, A Lee was the head coach of Club A.",
                "A Lee",
            ),
            (
                "Which employer did she work for?",
                "Three years before June 2007 is June 2004. At that time, she worked for Coast College.",
                "Coast College",
            ),
            (
                "Where was she educated?",
                "She studied law at Central University. The table does not provide exact dates.",
                "Central University",
            ),
            (
                "Which political party did he belong to?",
                "There is no evidence. Historically, he joined Blue Party later in his career.",
                "",
            ),
            ("Which employer did she work for?", "She worked for Alpha. She worked for Beta.", ""),
            ("Which employer did she work for?", "She might have worked for Alpha.", ""),
            ("Which employer did she work for?", "No employer can be identified from the table.", ""),
            (
                "Which employer did she work for?",
                "Final answer: **River Works**.\n\nSources: [1]",
                "River Works",
            ),
            (
                "Where was he educated?",
                "The table does not state his place of education. If he studied abroad, he might have attended College A.",
                "",
            ),
            (
                "Which employer did she work for?",
                "No explicit evidence. Additional source data would be needed.",
                "",
            ),
            (
                "Which team did he play for?",
                "He played for A.C. Example for 2 years before moving.",
                "A.C. Example",
            ),
            ("Which employer did she work for?", "Answer: Alpha.\nAnswer: Beta.", ""),
        ]:
            with self.subTest(text=t):
                r = parse(q, t)
                self.assertEqual(r["final_answer"], v)
                if v:
                    self.assertEqual(v, t[r["start"] : r["end"]])
                if r["status"] == "ABSTAIN":
                    self.assertEqual(r["abstention_text"], t[r["abstention_start"] : r["abstention_end"]])
