"""Mock HTTP, synthetic documents and synthetic reference values only."""
import json
import io
import shutil
import tempfile
import time
import unittest
from contextlib import asynccontextmanager, redirect_stdout
from pathlib import Path
from unittest.mock import patch
import httpx
from temporal583.materials import read, sha
from temporal583.runtime import EmbeddingFunc, create_graph
from . import qa, score, answers


class Checks(unittest.IsolatedAsyncioTestCase):
    def test_open_spans(self):
        cases = [
            ("**Final Answer:** Example College.\n\nEvidence: excerpt", "Example College"),
            ("She worked for **Example Bank** in March 2001.", "Example Bank"),
            ("In May 1999, **Alice Lee** was the head coach of Team X.", "Alice Lee"),
            (
                "They were educated at Alpha College and Beta Institute.",
                "Alpha College and Beta Institute",
            ),
            (
                "Final Answer:\n- Alpha Institute\n- Beta College\n\nExplanation",
                "Alpha Institute\n- Beta College",
            ),
            ("She worked for Alpha. She worked for Beta.", ""),
            ("Answer: North.\nAnswer: South.", ""),
            ("She worked for North.\nFinal Answer: South.", "South"),
            ("If she worked for Alpha, this might be possible.", ""),
            ("Final Answer: She worked for neither North nor South.", ""),
            ("Possible alternatives:\n- North\n- South", ""),
            ("The timeline was incomplete. Therefore, she worked for Example Bank.", "Example Bank"),
            ("I don't have enough information to answer this question.", ""),
            ("No explicit evidence.", ""),
            ("The supplied sources do not mention the employer.", ""),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                row = answers.parse("Which institution?", text)
                self.assertEqual(row["final_answer"], expected)
                if expected:
                    self.assertEqual(text[row["start"] : row["end"]], expected)
        self.assertEqual(row["status"], "ABSTAIN")

    async def test_online(self):
        @asynccontextmanager
        async def slot():
            yield 0

        async def disabled(*_):
            raise AssertionError("No remote or local embeddings")

        cfg = read(qa.BASE / "baseline_config.json")
        common = cfg["common"]
        requests = []

        def receive(request):
            requests.append(json.loads(request.content))
            if len(requests) > 3:
                return httpx.Response(502, text="mock failure")
            msg = [
                '("entity"<|>"at"<|>"2023"<|>"year")<|COMPLETE|>',
                '("granularity"<|>"year")<|COMPLETE|>',
                "**Answer:** Example Bank.",
            ][len(requests) - 1]
            return httpx.Response(
                200,
                json=dict(
                    model="mock",
                    choices=[
                        dict(
                            finish_reason="stop",
                            message=dict(content=msg, reasoning_content="Forbidden"),
                        )
                    ],
                ),
            )

        chunks = {
            "c": dict(
                chunk_id="c",
                document_id="d",
                full_doc_id="d",
                start=0,
                end=7,
                content="A met B",
                chunk_order_index=0,
            )
        }
        item = {"query_id": "mock:query:0", "question": "Which employer in 2023?"}
        with tempfile.TemporaryDirectory() as tmp:
            async with httpx.AsyncClient(transport=httpx.MockTransport(receive)) as client:
                api = qa.Client(
                    common,
                    client,
                    Path(tmp),
                    common["model_roles"]["online"]["chat_completions_url"],
                    "mocksecret",
                    slot,
                )
                graph = create_graph(cfg, Path(tmp), EmbeddingFunc(1024, 8192, disabled), api.call)
                graph._temporal_hierarchy = {"2023": {"level": 0, "sub_communities": []}}
                kg = graph.chunk_entity_relation_graph
                await kg.upsert_node("A", {})
                await kg.upsert_node("B", {})
                await kg.upsert_edge("A", "B", {"source_id": {"2023": "c"}})
                await graph.text_chunks.upsert(chunks)
                with patch.object(
                    graph.relations_vdb,
                    "query",
                    return_value=[dict(id="r", entity_name="A_B_2023", similarity=0.8)],
                ):
                    for _ in range(2):
                        r = await api.ask(graph, cfg["methods"]["TG-RAG"], item, chunks)
                        self.assertEqual(r["raw"]["status"], "SUCCESS")
                        self.assertEqual(r["delivered"]["document_ids"], ["d"])
                        self.assertEqual(answers.answer(r["raw"])["final_answer"], "Example Bank")
                        idx = {x["id"]: x for x in api.attempts}
                        qa.verify_requests(item, r, idx, common, api.prompts)
                    api.attempts[0]["body"]["n"] = 2
                    with self.assertRaisesRegex(ValueError, "Request body mismatch"):
                        qa.verify_requests(item, r, idx, common, api.prompts)
                    self.assertEqual(
                        [x["max_completion_tokens"] for x in requests], [32768, 32768, 65536]
                    )
                    item["query_id"] = "mock:query:1"
                    for _ in range(2):
                        r = await api.ask(graph, cfg["methods"]["TG-RAG"], item, chunks)
                        self.assertEqual(r["raw"]["status"], "HTTP_ERROR")
                        self.assertEqual(answers.answer(r["raw"])["status"], "FAILED")
                    self.assertEqual(len(requests), 4)
                    for x in requests:
                        self.assertEqual(x["model"], "gpt-5.6-terra")
                        self.assertFalse(set(x) & {"temperature", "top_p", "thinking", "max_tokens"})

    def test_synthetic_freeze_and_official_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "mock"
            package = root / "fixture"
            for d in (
                folder / "requests",
                folder / "records",
                package / "evaluation",
                package / "data/complextr112",
            ):
                d.mkdir(parents=True)
            for name in ("score_answers.py", "native_dyg_evaluate.py", "return_template.json"):
                shutil.copyfile(score.PACKAGE / name, package / name)
            items = []
            labels = []
            common = read(qa.BASE / "baseline_config.json")["common"]
            spec = common["model_roles"]["online"]
            prompts = qa.get_prompts()
            cfg = dict(parser_sha256=sha(qa.PARSER), query_param={}, common=common)
            cfg["source_sha256"] = {
                n: sha(qa.ROOT / n)
                for n in ("complextr329/score.py", "tgqa/score.py", "temporal583/materials.py")
            }
            for j in range(329):
                qid = "mock:query:" + str(j)
                item = dict(query_id=qid, question="Which employer in 2023?")
                items.append(item)
                labels.append(
                    dict(
                        query_id=qid,
                        answer="Example Bank",
                        original_reference_answers=["Example Bank", "Another"]
                        if j < 70
                        else ["Example Bank"],
                        reference_document_ids=["d"],
                    )
                )
                text = "Answer: Example Bank." if j else "No explicit evidence."
                ids = []
                for stage, name in enumerate(qa.TEMPLATES["online"]):
                    rid = f"id{j}_{stage}"
                    ids.append(rid)
                    messages = [dict(role="user", content=item["question"])]
                    if name == qa.ANSWER:
                        messages.insert(
                            0,
                            dict(
                                role="system",
                                content=prompts[name].format(
                                    context_data="mock", response_type="Multiple Paragraphs"
                                ),
                            ),
                        )
                    body = {k: spec[k] for k in ("model", "reasoning_effort", "stream", "n")}
                    body.update(
                        messages=messages, max_completion_tokens=65536 if name == qa.ANSWER else 32768
                    )
                    url = spec["chat_completions_url"]
                    rpc = dict(
                        id=rid,
                        query_id=qid,
                        template=name,
                        state="SUCCESS",
                        retry_limit=0,
                        retry_number=0,
                        body=body,
                        template_sha256=qa.digest(prompts[name].encode()),
                        content=text,
                        url=url,
                        body_sha256=qa.digest(httpx.Request("POST", url, json=body).content),
                        receipt=json.dumps({"choices": [{"message": {"content": text}}]}),
                    )
                    qa.atomic(folder / "requests" / f"{rid}.json", rpc)
                raw = dict(
                    **item,
                    raw_response=text,
                    raw_response_id=rid,
                    request_ids=ids,
                    status="SUCCESS",
                    failure_reason=None,
                )
                source = dict(query_id=qid, status="KNOWN", document_ids=["d"], context="mock")
                row = dict(
                    query_id=qid,
                    query_param={},
                    elapsed=1,
                    graph_retrieval_seconds=0.1,
                    native_counts={},
                    raw=raw,
                    delivered=source,
                    native=source,
                    capacity=dict(query_id=qid, evidence_proxy_tokens=5, request_proxy_tokens=8),
                )
                qa.atomic(folder / "records" / (qa.token(qid) + ".json"), row)
            qa.atomic(folder / "resolved_config.json", cfg)
            qa.atomic(folder / "prompt_manifest.json", [])
            (folder / "official_commit_and_patch.diff").write_text("fixture")
            shutil.copyfile(qa.PARSER, folder / "parser_snapshot.py")
            qa.freeze(folder, items, cfg, time.time(), time.monotonic(), [], {})
            qa.lines(package / score.LABEL, labels)
            qa.lines(package / "data/complextr112/queries.jsonl", items)
            qa.atomic(
                package / "manifest.json",
                {
                    "files": {
                        p.relative_to(package).as_posix(): {"sha256": sha(p)}
                        for p in package.rglob("*")
                        if p.is_file()
                    }
                },
            )
            with patch.object(score, "PACKAGE", package), patch.object(
                score, "BASE", root / "6425000a5400dced"
            ), patch.object(score, "MANIFEST", sha(package / "manifest.json")), redirect_stdout(
                io.StringIO()
            ):
                (score.BASE / "input").mkdir(parents=True)
                shutil.copyfile(
                    package / "data/complextr112/queries.jsonl", score.BASE / "input/queries.jsonl"
                )
                score.evaluate(folder)
                score.evaluate(folder)
                result = read(folder / "scores.json")
                self.assertEqual(result["Common_correct_contains_gold"], 328)
                self.assertEqual(result["DyG_native_correct"], 328)
                self.assertEqual(
                    result["multi_answer_subset"]["OriginalReference_percent"]["OriginalReference_ALL"],
                    0,
                )
                self.assertEqual(
                    read(folder / "retrieval_metrics.json")["Delivered"]["full_mean"]["P@5"], 0.2
                )
                (folder / "final_answers_with_spans.jsonl").write_text("tampered")
                with self.assertRaisesRegex(ValueError, "Changed output"):
                    score.evaluate(folder)


if __name__ == "__main__":
    unittest.main()
