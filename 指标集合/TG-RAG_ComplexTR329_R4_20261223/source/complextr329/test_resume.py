"""Purely synthetic recovery tests, with isolated SQLite stores and mock transports."""
from contextlib import closing, redirect_stdout
import io
import json
import logging
import os
import tempfile
from functools import partial
from unittest.mock import patch
import unittest

import httpx
import numpy as np

from . import test_build as fixtures
from . import resume as rec
from temporal583.runtime import EmbeddingFunc
from temporal583.materials import read


class Recovery(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        case = fixtures.Pipeline()
        self.case = case
        case.addCleanup = self.addCleanup
        directory = tempfile.gettempdir()
        if os.name == "nt" and not directory.startswith("\\\\?\\"):
            directory = "\\\\?\\" + directory
        with patch.object(
            tempfile, "TemporaryDirectory", partial(tempfile.TemporaryDirectory, dir=directory)
        ):
            case.setUp()
        level = logging.root.manager.disable
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, level)
        self.first = True
        self.new_reject = False
        self.refuse_terra = False
        self.calls = []
        self.failures = []
        self.base_receive = case.receive
        case.receive = self.receive

    def receive(self, req):
        self.assertNotIn("authorization", req.headers)
        body = json.loads(req.content)
        is_report = "response_format" in body
        self.calls.append(body)
        if body["model"] == "gpt-5.6-terra":
            self.assertNotIn("max_tokens", body)
            self.assertNotIn("thinking", body)
            self.assertEqual(body["max_completion_tokens"], 65536)
            self.assertTrue(any(x["messages"] == body["messages"] for x in self.failures))
            if self.refuse_terra:
                return httpx.Response(400, json={"error": {"code": "1301"}})
        elif self.first and (len(self.calls) <= 4 or is_report) or self.new_reject and is_report:
            self.failures.append(body)
            return httpx.Response(400, json={"error": {"code": "1301"}})
        response = self.base_receive(req)
        if is_report:
            return response
        data = response.json()
        msg = data["choices"][0]["message"]
        msg["content"] = msg["content"].replace('"2023"', '"2023-Q1"').replace('"year"', '"quarter"')
        return httpx.Response(200, json=data)

    async def initial(self):
        with self.assertRaises(Exception):
            await self.case.simulate()
        self.assertEqual(len(self.failures), 5)
        self.assertTrue("response_format" in self.failures[-1])
        self.first = False
        self.calls.clear()

    async def recover(self):
        async def embed(texts):
            return np.ones((len(texts), 1024), dtype=np.float32) / 32

        case = self.case
        transport = httpx.MockTransport(self.receive)
        async with httpx.AsyncClient(transport=transport) as terra:
            with closing(
                rec.RecoveryLedger(
                    case.root / "build",
                    read(fixtures.BASE / "prompt_manifest.json"),
                    case.cfg["common"],
                    terra,
                    mock=True,
                    pools=[case.root / "slots"],
                )
            ) as ledger, redirect_stdout(io.StringIO()):
                result = await rec.run(
                    case.root,
                    case.docs,
                    case.chunks,
                    {},
                    case.cfg,
                    ledger,
                    transport=transport,
                    embed=EmbeddingFunc(1024, 8192, embed),
                )
                self.assertFalse(ledger.pending())
                self.assertEqual(ledger.automatic_retries, 0)
                return result

    async def test_recover_and_replay(self):
        await self.initial()
        result = await self.recover()
        self.assertEqual(result["status"], "COMPLETE")
        self.assertTrue(result["mixed_build"])
        self.assertGreaterEqual(sum(x["model"] == "gpt-5.6-terra" for x in self.calls), 5)
        counts = result["graph_counts"]
        self.assertEqual((counts["documents"], counts["windows"]), (112, 160))
        self.assertEqual(counts["time_nodes"], counts["reports"])
        self.assertGreater(counts["time_edges"], 0)
        self.assertEqual(
            sum(
                x["count"]
                for x in result["provider_usage"]
                if x["template"] == rec.job.EXTRACT and x["kind"] == "reused"
            ),
            156,
        )
        folder = self.case.root / "build"
        (folder / "complete.json").rename(folder / "archived.json")
        self.calls.clear()
        await self.recover()
        self.assertEqual(self.calls, [])

    async def test_block_failed_terra(self):
        await self.initial()
        self.refuse_terra = True
        with self.assertRaises(ValueError):
            await self.recover()
        count = len(self.calls)
        self.assertEqual(count, 1)
        with self.assertRaises(ValueError):
            await self.recover()
        self.assertEqual(len(self.calls), count)
        self.assertFalse((self.case.root / "build" / "complete.json").exists())

    async def test_new_refusal_once(self):
        await self.initial()
        self.new_reject = True
        await self.recover()
        self.assertGreater(len(self.failures), 5)
        self.assertEqual(len(self.failures), sum(x["model"] == "gpt-5.6-terra" for x in self.calls))

    async def test_changed_community_uses_current_input(self):
        await self.initial()
        from temporal583 import runtime

        original = runtime.completion

        def changed_context(*args, **kwargs):
            call, client = original(*args, **kwargs)

            async def submit(prompt, *a, **kw):
                if kw.get("response_format"):
                    prompt += "\nChanged synthetic community evidence"
                return await call(prompt, *a, **kw)

            return submit, client

        with patch.object(runtime, "completion", changed_context):
            result = await self.recover()
        self.assertEqual(len(result["superseded"]), 1)
        self.assertEqual(sum(x["model"] == "gpt-5.6-terra" for x in self.calls), 4)
        self.assertTrue(any("Changed synthetic" in x["messages"][0]["content"] for x in self.calls))


if __name__ == "__main__":
    unittest.main()
