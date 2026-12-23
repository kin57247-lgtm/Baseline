"""Mock-only construction, persistence, resume and zero-retry checks."""
import io
import logging
import json
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np

from . import build as job
from .corpus import RUN
from temporal583.materials import read
from temporal583.runtime import EmbeddingFunc, completion

BASE = RUN / job.FREEZE


class Pipeline(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = read(BASE / "baseline_config.json")
        self.sent = 0
        self.reject = False
        self.docs = {}
        self.chunks = {}
        for n in range(112):
            did = f"doc-{n}"
            texts = [f"A and B met in 2023, source {n}, item {i}." for i in range(1 + (n < 48))]
            self.docs[did] = dict(doc="".join(texts), title="mock")
            offset = 0
            for j, text in enumerate(texts):
                cid = f"complextr-chunk-{len(self.chunks):04d}"
                self.chunks[cid] = dict(
                    chunk_id=cid,
                    document_id=did,
                    source_window=j,
                    content=text,
                    start=offset,
                    end=offset + len(text),
                    full_doc_id=did,
                    tokens=16,
                    chunk_order_index=j,
                )
                offset += len(text)

    def ledger(self):
        return closing(
            job.ConstructionLedger(
                self.root / "build",
                read(BASE / "prompt_manifest.json"),
                1,
                mock=True,
                pools=[self.root / "slots"],
            )
        )

    def receive(self, req):
        self.assertNotIn("authorization", req.headers)
        self.sent += 1
        body = json.loads(req.content)
        if self.reject and self.sent == 1:
            return httpx.Response(400, json={"error": {"code": "1301"}})
        if body.get("response_format"):
            text = json.dumps(
                dict(title="probe", summary="meeting", rating=1, rating_explanation="test", findings=[])
            )
        elif "source " in body["messages"][0]["content"]:
            text = (
                '("entity"<|>"A"<|>"person"<|>"person A")##'
                '("entity"<|>"B"<|>"person"<|>"person B")##'
                '("entity"<|>"2023"<|>"year"<|>"year")##'
                '("relationship"<|>"2023"<|>"A"<|>"B"<|>"met")<|COMPLETE|>'
            )
        else:
            text = "Meeting in 2023"
        return httpx.Response(
            200, json={"choices": [dict(finish_reason="stop", message=dict(content=text))]}
        )

    async def simulate(self):
        async def encode(texts):
            return np.ones((len(texts), 1024), dtype=np.float32) / 32

        def mock_completion(common, stage, ledger, live):
            return completion(common, stage, ledger, transport=httpx.MockTransport(self.receive))

        with self.ledger() as ledger, patch.object(job, "ROOT", self.root), patch(
            "temporal583.runtime.completion", mock_completion
        ), patch(
            "temporal583.runtime.local_bge", return_value=(EmbeddingFunc(1024, 8192, encode), {})
        ), redirect_stdout(
            io.StringIO()
        ):
            result = await job.build(self.root, self.cfg, self.docs, self.chunks, {}, ledger, "cpu")
            self.assertEqual(ledger.automatic_retries, 0)
            self.assertEqual(
                ledger.db.execute("select count(*) from attempts where parent is not null").fetchone()[
                    0
                ],
                0,
            )
            return result, ledger.reused

    async def test_graph_and_reuse(self):
        result, _ = await self.simulate()
        self.assertEqual(result, "COMPLETE")
        info = job.status(self.root / "build")
        self.assertEqual(info["graph_counts"]["windows"], 160)
        self.assertGreater(info["graph_counts"]["reports"], 0)
        self.assertTrue(Path(info["graph_path"]).is_dir())
        # Simulate a lost completion marker in this temporary mock store only.
        (self.root / "build" / "complete.json").rename(self.root / "old.json")
        n = self.sent
        state, reused = await self.simulate()
        self.assertEqual((state, self.sent, reused), ("COMPLETE", n, n))

    async def test_failure_isolated(self):
        self.reject = True
        result, _ = await self.simulate()
        self.assertEqual(result, "PARTIAL")
        info = job.status(self.root / "build")
        self.assertEqual(info["failed_window_count"], 1)
        self.assertFalse((self.root / "build" / "complete.json").exists())
        with self.ledger() as ledger:
            self.assertEqual(len(ledger.pending()), 1)

    async def test_service_failure_stops_queue(self):
        def unavailable(req):
            self.sent += 1
            return httpx.Response(502, text="offline test")

        self.receive = unavailable
        previous = logging.root.manager.disable
        logging.disable(logging.CRITICAL)
        try:
            with self.assertRaisesRegex(ValueError, "Provider stopped"):
                await self.simulate()
        finally:
            logging.disable(previous)
        self.assertEqual(self.sent, 1)
        metrics = read(next((self.root / "results").glob("*/*_metrics.json")))
        self.assertEqual(metrics["status"], "FAILED")
        self.assertEqual(metrics["processed"], 1)
        self.assertFalse((self.root / "build" / "complete.json").exists())

    def test_status_read_only(self):
        self.assertEqual(job.status(self.root / "build")["status"], "NOT_STARTED")
        self.assertFalse((self.root / "build").exists())
        for path in ("input/queries.jsonl", "evaluation/context.jsonl", "test_labels.jsonl"):
            with self.assertRaises(PermissionError):
                job.restrict_inputs("open", (path,))


if __name__ == "__main__":
    unittest.main()
