import unittest
from .parser_v2 import parse


class ParserTests(unittest.TestCase):
    def check(self, text, status, expected="", question="Did the situation change?"):
        result = parse(question, text)
        self.assertEqual((result["status"], result["final_answer"]), (status, expected))
        if expected:
            self.assertEqual(text[result["start"]:result["end"]], expected)
        else:
            self.assertIsNone(result["start"])
            self.assertIsNone(result["end"])
        if status == "ABSTAIN":
            self.assertTrue(result["abstention_text"])
            self.assertEqual(text[result["abstention_start"]:result["abstention_end"]], result["abstention_text"])

    def test_priority(self):
        self.check("No. Initial impression.\n\n**Final Answer:** Yes, after revision.", "PARSED", "Yes")
        self.check("Yes. Later reports say otherwise.\nNo.", "UNPARSED")
        self.check("No. The details are incomplete.", "PARSED", "No")
        self.check("Based on the excerpt, the answer is **yes**.", "PARSED", "yes")
        self.check("Broadly, yes. However, I cannot verify the exact date.", "PARSED", "yes")
        self.check("No—this happened earlier.", "PARSED", "No")

    def test_refusals(self):
        for msg in ("I can’t determine this.", "I can't determine this.", "I cannot determine this.",
                    "No determination can be made.", "No explicit evidence.",
                    "It is not possible to determine which one.", "I cannot verify the claim.",
                    "The table is empty. Therefore, there is insufficient evidence to compare."):
            self.check(msg, "ABSTAIN")
        self.check("It could be yes or no.", "UNPARSED")
        self.check('The witness said “yes”.\n\nThat quote is ambiguous.', "UNPARSED")
        self.check("The provided material does not include the two reports.", "UNPARSED")

    def test_labels(self):
        q = "Is the reporting consistent or inconsistent?"
        self.check("The reports are **inconsistent**.\n\nThey differ.", "PARSED","inconsistent",q)
        self.check("I cannot tell whether they are consistent or inconsistent.","ABSTAIN",question=q)
        self.check("If the text were available, it might be consistent.", "UNPARSED",question=q)
        self.check("The reports are not consistent.", "PARSED","The reports are not consistent",q)
        self.check("Conclusion: **Lake A** [1]\n\nBackground.", "PARSED","Lake A","Which lake?")
        self.check("The result is unclear.\n\nFinal answer: Blue Lake.", "PARSED","Blue Lake","Which lake?")
        self.check("🔎 Supporting material.\n\nAnswer: **Yes**.","PARSED","Yes")

    def test_compound(self):
        q = "Did A occur?\n\nDid B occur?"
        self.check("Yes; No.", "PARSED", "Yes; No",q)
        self.check("Yes. Details about A.", "UNPARSED", question=q)
        self.check("Yes. Details about A.\nNo. Details about B.", "UNPARSED", question=q)
        self.check("I cannot determine either comparison.", "ABSTAIN", question=q)
