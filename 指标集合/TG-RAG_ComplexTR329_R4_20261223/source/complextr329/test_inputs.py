"""Read-only regression tests against the accepted input freeze."""
import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from . import corpus
from .prepare import guard, verify

FREEZE = "6425000a5400dced"


class InputTests(unittest.TestCase):
    def test_replay(self):
        verify(FREEZE)

    def test_build_does_not_open_questions(self):
        original = Path.open

        def restricted(path, *args, **kwargs):
            if path.name == "queries.jsonl":
                raise AssertionError("Build opened questions")
            return original(path, *args, **kwargs)

        with patch.object(Path, "open", restricted):
            folder, cfg, expected = corpus.validate(FREEZE, stage="build")
            self.assertEqual(cfg["common"]["automatic_retries"], 0)
            docs, chunks, stats = corpus.load_corpus(folder, expected)
            self.assertEqual((len(docs),len(chunks)),(112,160))
            for doc in docs.values():
                self.assertEqual(doc["metadata"], {})
                self.assertEqual(doc["doc"], "".join(
                    chunks[c]["content"][:chunks[doc["chunk_ids"][n+1]]["start"]-chunks[c]["start"]]
                    if n+1 < len(doc["chunk_ids"]) else chunks[c]["content"]
                    for n,c in enumerate(doc["chunk_ids"])))

    def test_no_routing_fields(self):
        folder, _, _ = corpus.validate(FREEZE, stage="online")
        for field in ("answer", "fact_context", "gold_date", "reference_document_ids"):
            bad = json.dumps({"query_id":"test","question":"Test?",field:"leak"})
            with self.subTest(field=field), patch.object(Path,"open",return_value=io.StringIO(bad)):
                with self.assertRaisesRegex(ValueError, "Unexpected fields"):
                    corpus.questions(folder)

    def test_changed_input_rejected(self):
        def changed(p):
            return "damaged" if p.name=="windows.jsonl" else original(p)
        original=corpus.sha
        with patch.object(corpus,"sha",side_effect=changed):
            with self.assertRaisesRegex(ValueError, "Changed staged file"):
                corpus.validate(FREEZE,stage="build")

    def test_access_guard(self):
        for target in ("evaluation/dummy.jsonl", ".env", "x_labels.jsonl"):
            with self.assertRaises(PermissionError):
                guard("open",(target,))
        with self.assertRaises(PermissionError):
            guard("socket.connect",(None,("192.0.2.1",443)))


if __name__=="__main__":
    sys.addaudithook(guard)
    unittest.main()
