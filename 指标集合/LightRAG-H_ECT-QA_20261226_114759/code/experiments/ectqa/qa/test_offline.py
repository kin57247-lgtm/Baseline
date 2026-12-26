"""Unit tests using only synthetic data, temporary folders and fake receipts."""
import asyncio
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from . import __main__ as qa
from . import online, evidence
from ..config import log, verified


def reply(code, content="", refusal=None):
    msg = dict(content=content, refusal=refusal)
    return SimpleNamespace(status_code=code, text=json.dumps(dict(
        choices=[dict(message=msg, finish_reason="stop")])))


class Offline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.client = Mock()
        self.api = online.Online(self.root, "fixture", ("https://example.invalid", "dummy-secret"),
                                 self.client, Mock(encode=lambda text, **kw: text), Mock())
        self.api.begin("fixture")
        self.api.evidence = "abc"
        self.msg = [dict(role="system", content="abc")]
        for stub in (patch.object(online.transport, "slot", return_value=nullcontext()),
                     patch.object(online.time, "sleep")):
            stub.start()
            self.addCleanup(stub.stop)

    def test_ceiling(self):
        self.client.post.return_value = reply(429)
        self.api.complete("keyword", self.msg)
        self.assertEqual(self.client.post.call_count, 11)
        self.assertEqual(len(list(log.ledger(self.root / "ledger", {}))), 11)
        self.assertTrue(self.api.failure)
        self.api.begin("fixture")
        self.api.complete("keyword", self.msg)
        self.assertEqual(self.client.post.call_count, 11)

    def test_resume(self):
        self.client.post.side_effect = [online.transport.httpx2.ReadTimeout("fake"),
                                        reply(503), reply(200, "UNKNOWN")]
        self.assertEqual(self.api.complete("answer", self.msg), "UNKNOWN")
        self.assertEqual(qa.outcome(self.api, dict(llm_response=dict(content="UNKNOWN")))[0], "ABSTAIN")
        self.api.begin("fixture")
        self.api.evidence = "abc"
        self.assertEqual(self.api.complete("answer", self.msg), "UNKNOWN")
        self.assertEqual(self.client.post.call_count, 3)
        with self.assertRaises(ValueError):
            self.api.complete("answer", [dict(content="abc changed")])

    def test_refusal(self):
        self.client.post.return_value = reply(200, refusal="declined")
        self.api.complete("answer", self.msg)
        self.assertEqual(qa.outcome(self.api, {}), ("ABSTAIN", "declined", "declined", None))
        self.client.post.assert_called_once()

    def test_auth(self):
        self.client.post.return_value = reply(401)
        self.api.complete("keyword", self.msg)
        self.assertTrue(self.api.halt)
        self.client.post.assert_called_once()
        self.api.halt = False
        path = self.root / self.api.calls["keyword"][0]
        record = log.read(path)
        record["run_id"] = "earlier"
        log.write(path, record)
        self.client.post.return_value = reply(200, "example")
        self.api.begin("fixture")
        self.assertEqual(self.api.complete("keyword", self.msg), "example")
        self.assertEqual(self.client.post.call_count, 2)

    def test_rendered_spans(self):
        from lightrag import operate, QueryParam
        from lightrag.utils import TiktokenTokenizer
        qa.c.tokenizer()
        rag = SimpleNamespace(entities_vdb=Mock(), relationships_vdb=Mock())
        sources = evidence.Sources.__new__(evidence.Sources)
        sources.windows = {"c": dict(chunk_id="w", document_id="d")}
        sources.tables = {"entity": {"a": {"chunk_ids": ["c"]}}, "relation": {}}
        trace = {}

        async def render():
            param = QueryParam(**qa.c.QUERY, stream=False)
            config = dict(tokenizer=TiktokenTokenizer())
            search = dict(final_entities=[dict(entity_name="a", description="demo")],
                          final_relations=[dict(src_id="a", tgt_id="b", description="demo")])
            with evidence.capture(rag, self.api, sources, trace):
                filtered = await operate._apply_token_truncation(search, param, config)
                await operate._build_context_str(
                    entities_context=filtered["entities_context"],
                    relations_context=filtered["relations_context"],
                    merged_chunks=[dict(content="text", file_path="d", chunk_id="c")],
                    query="fixture", query_param=param, global_config=config)
        asyncio.run(render())
        self.assertEqual([s["kind"] for s in trace["spans"]], ["entity", "relation", "chunk"])
        for s in trace["spans"]:
            self.assertEqual(self.api.evidence[s["context_start"]:s["context_end"]], s["text"])

    def test_interrupted(self):
        self.client.post.side_effect = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.api.complete("answer", self.msg)
        self.api.begin("fixture")
        self.api.evidence = "abc"
        self.api.complete("answer", self.msg)
        self.client.post.assert_called_once()
        self.assertEqual(qa.outcome(self.api, {})[0], "NO_RECEIPT")

    def test_budget(self):
        self.api.evidence = "x" * 65536
        self.api.complete("answer", [dict(content=self.api.evidence)])
        self.assertFalse(self.api.sent)
        self.client.post.assert_not_called()
        self.assertEqual(online.PARAMS["keyword"]["max_completion_tokens"], 8192)
        self.assertEqual(online.PARAMS["answer"]["max_completion_tokens"], 65536)

    def test_handoff(self):
        self.api.sent = True
        w = dict(document_id="doc", chunk_id="win", start=0, end=3,
                 source_sha256=hashlib.sha256(b"abc").hexdigest())
        unit = dict(rank=1, kind="chunk", unit_id="win", score=None, sources=[w])
        trace = dict(ranked=[unit], ranking="fixture", spans=evidence.spans("abc", [(unit, "bc")]))
        q = dict(query_id="demo", question="fixture")
        row = dict(task_id="demo", **q, status="OK", answer="demo", raw_response="demo",
                   ledger_ref="demo", answer_items=None, **evidence.fields(self.api, trace))
        path = self.root / "rows.jsonl"
        log.write(path, [row], lines=True)
        validate = runpy.run_path(str(verified("verify.py")))["validate"]
        validate(dict(task_id="demo"), ({"doc": dict(text="abc")}, {"win": w}, {"demo": q}), path)
