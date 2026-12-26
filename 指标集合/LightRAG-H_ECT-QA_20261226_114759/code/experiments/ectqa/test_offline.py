"""No model, graph, user credentials or external services are involved."""
import asyncio
from copy import deepcopy
from contextlib import nullcontext
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
import unittest
from unittest.mock import patch

from . import build, transport
from .transport import Journal, log, httpx2, pending


class JournalTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.responses = []
        self.posts = []
        self.key = "unit-test-placeholder-only"
        self.env = self.root / ".env"
        self.env.write_text(
            'GRAPH_BUILD_API_URL="https://open.bigmodel.cn/api/coding/paas/v4/"\n'
            f'GRAPH_BUILD_API_KEY="{self.key}"\n'
            "ANSWER_API_URL=https://sub2.de5.net/v1/chat/completions\n"
            "ANSWER_API_KEY=terra-placeholder-only\n",
            encoding="utf-8-sig",
        )
        env = patch.object(transport, "ENV_FILE", self.env)
        env.start()
        self.addCleanup(env.stop)
        self.glm = Journal(self.root, "fixed", transport.credentials(False), self)
        self.terra = Journal(self.root, "fixed", transport.credentials(True), self, terra=True)
        self.msg = [{"role": "user", "content": "Synthetic input"}]
        lock = patch.object(transport, "slot", nullcontext)
        lock.start()
        self.addCleanup(lock.stop)

    def post(self, url, content, headers):
        role = self.terra if json.loads(content)["model"] == "gpt-5.6-terra" else self.glm
        self.assertEqual(url, role.endpoint)
        self.assertEqual(headers["Authorization"], "Bearer " + role.key)
        self.posts.append(json.loads(content))
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return httpx2.Response(result[0], json=result[1])

    def test_file_credentials(self):
        self.assertEqual(self.glm.key, self.key)
        self.assertEqual(self.terra.key, "terra-placeholder-only")
        self.env.write_text(
            "GRAPH_BUILD_API_URL=https://example.invalid/\nGRAPH_BUILD_API_KEY=private-test\n"
        )
        with self.assertRaisesRegex(ValueError, "GRAPH_BUILD_API_URL") as err:
            transport.credentials(False)
        self.assertNotIn("private-test", str(err.exception))
        self.env.write_text("ANSWER_API_URL=https://sub2.de5.net/v1\n")
        with self.assertRaisesRegex(ValueError, "ANSWER_API_KEY"):
            transport.credentials(True)
        self.env.unlink()
        with self.assertRaisesRegex(ValueError, "Missing credentials file"):
            transport.credentials(False)

    def test_success_replay(self):
        self.responses = [
            (200, {"choices": [{"finish_reason": "stop", "message": {"content": "result"}}]})
        ]
        for _ in range(2):
            self.assertEqual(self.glm.complete("doc", self.msg, "window"), "result")
        self.assertEqual(len(self.posts), 1)
        self.assertEqual(self.posts[0]["max_tokens"], 65536)
        self.assertNotIn("max_completion_tokens", self.posts[0])
        self.assertEqual(log.export(self.root)["total"]["requests"], 1)
        for f in self.root.rglob("*.json"):
            self.assertNotIn(self.key, f.read_text("utf8"))

    def test_refusal_is_separate(self):
        self.responses = [
            (400, {"error": {"code": "1301"}}),
            (200, {"choices": [{"finish_reason": "stop", "message": {"content": "fallback"}}]}),
        ]
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                self.glm.complete("doc", self.msg, "window")
        self.assertEqual(len(self.posts), 1)
        (row,) = pending(self.root, "fixed")
        self.assertFalse(pending(self.root, "other"))
        for _ in range(2):
            self.terra.attempt("doc", self.msg, "window", row["request_id"])
        self.assertEqual(self.glm.complete("doc", self.msg, "window"), "fallback")
        self.assertEqual(len(self.posts), 2)
        self.assertEqual(self.posts[0]["messages"], self.posts[1]["messages"])
        self.assertEqual(self.posts[1]["model"], "gpt-5.6-terra")
        self.assertNotIn("thinking", self.posts[1])
        self.assertNotIn("max_tokens", self.posts[1])
        self.assertEqual(self.posts[1]["max_completion_tokens"], 65536)
        self.assertEqual(pending(self.root, "fixed"), [])
        self.assertEqual(log.export(self.root)["total"]["requests"], 2)

    def test_no_retry_or_fallback(self):
        self.responses = [
            (429, {}),
            (503, {}),
            (400, {"error": {"code": "other"}}),
            httpx2.ReadTimeout("timeout"),
            (200, {"choices": [{"finish_reason": "length", "message": {}}]}),
        ]
        for i in range(5):
            for _ in range(2):
                with self.assertRaises(RuntimeError):
                    self.glm.complete("doc", [dict(role="user", content=str(i))], "window")
        self.assertEqual(len(self.posts), 5)
        self.assertFalse(pending(self.root, "fixed"))
        self.assertEqual(log.export(self.root)["total"]["no_receipt"], 1)

    def test_callback_survives_config_copy(self):
        self.client_lock = RLock()
        adapter = build.Adapter(self.glm)
        config = build.arguments(adapter.invoke)
        callback = deepcopy(config["role_llm_configs"])["extract"]["func"]
        adapter.doc = "current-doc"
        adapter.windows = [dict(fragment="current input", chunk_id="current-window")]
        with patch.object(self.glm, "complete", return_value="ok") as complete:
            result = asyncio.run(callback("current input", system_prompt="system"))
        self.assertEqual(result, "ok")
        self.assertEqual(complete.call_args.args[0], "current-doc")
        self.assertEqual(complete.call_args.args[2], "current-window")

    def test_native_callback(self):
        self.responses = [
            (200, {"choices": [{"finish_reason": "stop", "message": {"content": "result"}}]})
        ] * 2
        a = build.Adapter(self.glm)
        a.doc = "doc"
        a.windows = [dict(fragment=" example ", chunk_id="c")]
        asyncio.run(a.invoke("input: example end", system_prompt="system"))
        asyncio.run(a.invoke("Description List: summary"))
        with self.assertRaises(ValueError):
            asyncio.run(a.invoke("unrelated text", system_prompt="system"))
        self.assertEqual(
            {r["operation"] for r in log.ledger(self.root, {})}, {"extraction", "summary"}
        )

    def test_cli_guard(self):
        for args in [["build"], ["adjudicate"], ["--live"]]:
            with patch("sys.argv", ["cmd", *args]), patch(
                "sys.stderr", io.StringIO()
            ), patch.object(build, "execute") as live:
                with self.assertRaises(SystemExit):
                    build.main()
                live.assert_not_called()
