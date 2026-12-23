import json
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import patch

import httpx

from temporal583.materials import RUN, read, save
from temporal583.runtime import EmbeddingFunc, create_graph
from .online import Online, evidence
from .parser import parse
from .score import doc_scores, literal


class Checks(unittest.IsolatedAsyncioTestCase):
    def test_parser(self):
        for text, expected in [
            ("**Yes**, this happened.\n\nWhy.", "Yes"),
            ("No, earlier.\n\nFinal Answer: **Yes**.", "Yes"),
            ("No, earlier.\nYes, later.", ""),
            ("Accordingly, the answer is no.", "no"),
            ("No explicit evidence.", "No explicit evidence."),
            ("**Answer:** A long specific thing\n\nExplanation: ...", "A long specific thing"),
        ]:
            with self.subTest(text=text):
                out = parse("Was it?", text)
                self.assertEqual(out["final_answer"], expected)
                if expected:
                    self.assertEqual(text[out["start"]:out["end"]], expected)
        self.assertEqual(parse("Was it?\n\nDid it?", "Yes; No.")["final_answer"], "Yes; No")
        self.assertEqual(parse("Was it?\n\nDid it?", "Yes.")["status"], "UNPARSED")

    def test_metrics(self):
        self.assertEqual(doc_scores(["a","a","c"], {"a"})["P@5"], .2)
        doc = {"a": "one  two three"}
        fact = [dict(document_id="a", fact="one two")]
        spans = [dict(document_id="a", start=0, end=4, text="one "),
                 dict(document_id="a", start=4, end=8, text=" two")]
        self.assertEqual(literal(fact, {"a"}, spans, doc)["Recall_whitespace"], 1)
        spans[1].update(start=5, text="two")
        self.assertEqual(literal(fact, {"a"}, spans, doc)["Recall_whitespace"], 0)

    def test_quota(self):
        chunks = {i: dict(document_id=i, start=0, end=1, content=i) for i in "abc"}
        trace = dict(context="a", ranked=[("a", 3), ("b", 2), ("c", 1)], selected=["a"], quota_stop=1)
        n, d, c = evidence(trace, 2, chunks, dict(state="SUCCESS"), None)
        self.assertEqual(n["document_ids"], ["a","b"])
        self.assertEqual(d["document_ids"], ["a"])
        self.assertEqual(c["drops"]["text_quota"], ["b"])
        self.assertEqual(c["drops"]["native_top_k"], ["c"])

    @patch("tgqa.online.retry_delay", return_value=0)
    async def test_local(self, delay):
        @asynccontextmanager
        async def slot():
            yield 0

        async def disabled(*args, **kwargs):
            raise AssertionError("No embedding")

        requests = []
        attempts = {}
        def receive(request):
            requests.append(json.loads(request.content))
            qid = item["query_id"]
            step = len(api.calls)
            key = (qid, step)
            attempts[key] = attempts.get(key, 0) + 1
            if qid == "failure":
                return httpx.Response(401, json={})
            if qid == "answer_failure" and step == 2:
                return httpx.Response(429, headers={"Retry-After": "2"}, json={})
            if qid == "recover" and step == 1 and attempts[key] <= 10:
                raise httpx.ReadTimeout("no receipt")
            if qid == "recover" and step == 2 and attempts[key] == 1:
                return httpx.Response(200, json={"choices": [
                    dict(message=dict(content="No"), finish_reason="length")]})
            text = ['("entity"<|>"at"<|>"2023"<|>"year")<|COMPLETE|>',
                    '("granularity"<|>"year")<|COMPLETE|>', "Yes, it did."][step]
            return httpx.Response(200, json={"model":"fake", "choices":[
                dict(message=dict(content=text, reasoning_content="No"), finish_reason="stop")]})

        cfg = read(RUN / "baseline_config.json")
        common = cfg["common"]
        item = dict(query_id="example", question="Did A meet B in 2023?")
        chunks = {"c": dict(chunk_id="c", document_id="d", full_doc_id="d", start=0, end=7,
                            chunk_order_index=0, content="A met B")}
        with tempfile.TemporaryDirectory() as tmp:
            async with httpx.AsyncClient(transport=httpx.MockTransport(receive)) as client:
                api = Online(common, client, Path(tmp), common["model_roles"]["online"]["chat_completions_url"],
                             "mock-secret", slot)
                graph = create_graph(cfg, Path(tmp), EmbeddingFunc(1024,8192,disabled), api.call)
                graph._temporal_hierarchy = {"2023": {"level":0, "sub_communities":[]}}
                kg = graph.chunk_entity_relation_graph
                await kg.upsert_node("A", {})
                await kg.upsert_node("B", {})
                await kg.upsert_edge("A", "B", {"source_id":{"2023":"c"}})
                await graph.text_chunks.upsert(chunks)
                with patch.object(graph.relations_vdb, "query", return_value=[
                         dict(id="r", entity_name="A_B_2023", similarity=.8)]):
                    for _ in range(2):
                        row = await api.ask(graph, cfg["methods"]["TG-RAG"], item, chunks)
                        self.assertEqual(row["native"]["document_ids"], ["d"])
                        self.assertEqual(row["delivered"]["document_ids"], ["d"])
                        self.assertEqual(row["answer"]["final_answer"], "Yes")
                    self.assertEqual([b["max_completion_tokens"] for b in requests], [32768,32768,65536])
                    item["query_id"] = "failure"
                    result = await api.ask(graph, cfg["methods"]["TG-RAG"], item, chunks)
                    self.assertEqual(result["answer"]["status"], "FAILED")
                    self.assertEqual(len(requests), 3+11)
                    self.assertEqual(result["raw"]["retry_count"], 10)
                    self.assertEqual(result["raw"]["status"], "AUTH")
                    self.assertEqual(len(set(result["raw"]["request_ids"])), 11)
                    self.assertEqual(len(set(r["body_sha256"] for r in api.attempts)), 1)
                    self.assertEqual([r["retry_number"] for r in api.attempts], list(range(11)))
                    self.assertEqual(delay.call_count, 10)

                    # Exhausted and successful steps must never be sent again on replay.
                    item["query_id"] = "answer_failure"
                    for _ in range(2):
                        failed = await api.ask(graph, cfg["methods"]["TG-RAG"], item, chunks)
                        self.assertEqual(failed["raw"]["status"], "RATE_LIMIT")
                        self.assertEqual(failed["answer"]["final_answer"], "")
                        self.assertEqual(failed["raw"]["failure_stage"], "local_rag_response")
                    self.assertEqual(attempts["answer_failure", 2], 11)
                    delay.assert_called_with(9, "2")

                    item["query_id"] = "recover"
                    for _ in range(2):
                        recovered = await api.ask(graph, cfg["methods"]["TG-RAG"], item, chunks)
                        self.assertEqual(recovered["answer"]["final_answer"], "Yes")
                        self.assertEqual(recovered["raw"]["retry_count"], 11)
                        self.assertEqual(recovered["raw"]["raw_response_id"], api.attempts[-1]["id"])
                    self.assertEqual([attempts["recover", i] for i in range(3)], [1, 11, 2])
                    self.assertEqual(api.attempts[-2]["state"], "TRUNCATED")
                    self.assertEqual(api.attempts[-1]["parent"], api.attempts[-2]["id"])

                    item["query_id"] = "interrupt"
                    row = await api.ask(graph, cfg["methods"]["TG-RAG"], item, chunks)
                    path = Path(tmp) / "interrupt_local_rag_response.json"
                    pending = read(path)
                    pending["state"] = "SENDING"
                    save(path, pending)
                    row = await api.ask(graph, cfg["methods"]["TG-RAG"], item, chunks)
                    self.assertEqual(read(path)["state"], "NO_RECEIPT")
                    self.assertEqual(row["raw"]["retry_count"], 1)
                    self.assertEqual([attempts["interrupt", i] for i in range(3)], [1, 1, 2])
                    self.assertEqual(len(list(Path(tmp).glob("*_*.json"))), len(requests))

                    item["query_id"] = "local_error"
                    with patch.object(graph, "aquery", side_effect=ValueError("offline")):
                        failed = await api.ask(graph, cfg["methods"]["TG-RAG"], item, chunks)
                        self.assertEqual(failed["raw"]["status"], "FAILED")
                    item["query_id"] = "next"
                    row = await api.ask(graph, cfg["methods"]["TG-RAG"], item, chunks)
                    self.assertEqual(row["answer"]["final_answer"], "Yes")
