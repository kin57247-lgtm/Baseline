"""Durable, single-writer request journal for a frozen TG-RAG build."""
import asyncio
import json
import sqlite3
import time
import uuid
from contextlib import ExitStack, asynccontextmanager
from email.utils import parsedate_to_datetime

import httpx
from filelock import FileLock, Timeout

from .materials import ROOT, check, digest

POOLS = (ROOT.parent / ".complextr-api-slots", ROOT.parent / "TH-RAG/temp/api-slots")
BUILD_RETRIES = 10
RETRY_STATUS = {408, 429, 500, 502, 503, 504}
RETRY_ERRORS = (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)


def retry_delay(number, retry_after):
    delay = min(2 ** number, 60)
    if retry_after:
        try:
            return max(delay, int(retry_after))
        except ValueError:
            try:
                return max(delay, parsedate_to_datetime(retry_after).timestamp() - time.time())
            except (ValueError, TypeError, OverflowError):
                pass
    return delay


@asynccontextmanager
async def shared_slot(pools=POOLS):
    for directory in pools:
        directory.mkdir(parents=True, exist_ok=True)
    while True:
        for index in range(8):
            with ExitStack() as stack:
                try:
                    for directory in pools:
                        stack.enter_context(FileLock(directory / f"{index}.lock", timeout=0,
                                                     preserve_lock_file=True, thread_local=False))
                except Timeout:
                    continue
                yield index
                return
        await asyncio.sleep(0.25)


def classify(response):
    if not response.is_success:
        return {401: "AUTH", 403: "FORBIDDEN", 429: "RATE_LIMIT"}.get(response.status_code, "HTTP_ERROR")
    try:
        choice = response.json()["choices"][0]
        msg = choice["message"]
        if msg.get("refusal") or choice.get("finish_reason") in ("content_filter", "sensitive"):
            return "REFUSED"
        if choice.get("finish_reason") == "length":
            return "TRUNCATED"
        if choice.get("finish_reason") == "stop" and isinstance(msg.get("content"), str) and msg["content"].strip():
            return "SUCCESS"
    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
        pass
    return "INVALID"


class BuildLedger:
    """A process lock covers graph writes and explicit recovery operations."""
    def __init__(self, folder, freeze, *, mock=False, concurrency=1, pools=POOLS,
                 automatic_retries=BUILD_RETRIES, retry_existing=False,
                 continue_after_failure=False, retry_all_failures=False):
        check(1 <= concurrency <= 8, "Concurrency must be between 1 and 8")
        folder.mkdir(exist_ok=True, parents=True)
        self.lock = FileLock(folder / "build.lock", timeout=0, preserve_lock_file=True)
        self.lock.acquire()
        self.mock, self.pools = mock, pools
        self.automatic_retries = automatic_retries
        self.retry_existing = retry_existing
        self.continue_after_failure = continue_after_failure
        self.retry_all_failures = retry_all_failures
        self.concurrency = concurrency
        self.window_events = {}
        self.run = uuid.uuid4().hex
        self.slots = asyncio.Semaphore(concurrency)
        self.keys = {}
        self.halted = False
        self.reused = self.active = self.peak = 0
        try:
            self.db = sqlite3.connect(folder / "requests.sqlite3")
            self.db.row_factory = sqlite3.Row
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS binding (id INTEGER PRIMARY KEY, freeze TEXT, mock INTEGER);
                CREATE TABLE IF NOT EXISTS attempts (
                    id INTEGER PRIMARY KEY, fingerprint TEXT NOT NULL, run TEXT NOT NULL,
                    parent INTEGER REFERENCES attempts(id), state TEXT NOT NULL, source TEXT,
                    template TEXT, request TEXT, started REAL, slot INTEGER, elapsed REAL,
                    http_status INTEGER, provider_id TEXT, receipt TEXT, error TEXT);
                CREATE INDEX IF NOT EXISTS by_request ON attempts(fingerprint, id);
                CREATE TABLE IF NOT EXISTS decisions (
                    attempt INTEGER PRIMARY KEY, decided REAL, reason TEXT);
            """)
            with self.db:
                self.db.execute("INSERT OR IGNORE INTO binding VALUES (1,?,?)", (freeze, mock))
                row = self.db.execute("SELECT * FROM binding WHERE id=1").fetchone()
                check((row["freeze"], row["mock"]) == (freeze, mock), "Ledger binding mismatch")
                self.db.execute("UPDATE attempts SET state='NO_RECEIPT',error='interrupted' WHERE state='SENDING'")
        except BaseException:
            self.close()
            raise

    def close(self):
        if hasattr(self, "db"):
            self.db.close()
        self.lock.release()

    def pending(self):
        return [dict(row) for row in self.db.execute("""
            SELECT id,source,template,state,http_status,error FROM attempts a
            WHERE state!='SUCCESS' AND NOT EXISTS (SELECT 1 FROM attempts WHERE parent=a.id)
            AND NOT EXISTS (SELECT 1 FROM decisions WHERE attempt=a.id)
        """)]

    def allow_once(self, attempt, reason):
        check(reason.strip(), "Record the recovery reason")
        check(any(row["id"] == attempt and row["state"] in
                  ("AUTH", "FORBIDDEN", "RATE_LIMIT", "HTTP_ERROR", "NO_RECEIPT")
                  for row in self.pending()), "Not eligible for explicit same-request recovery")
        with self.db:
            self.db.execute("INSERT INTO decisions VALUES (?,?,?)", (attempt, time.time(), reason))

    def summary(self):
        counts = {r[0]: r[1] for r in self.db.execute("SELECT state,count(*) FROM attempts GROUP BY state")}
        return dict(states=counts, pending=self.pending(), reused_this_run=self.reused,
                    automatic_retries=self.automatic_retries,
                    peak_this_run=self.peak, run=self.run, mock=self.mock,
                    attempts=sum(counts.values()))

    async def send(self, client, req, meta):
        check(meta["mock"] == self.mock and meta["stage"] == "build", "Wrong ledger scope")
        key = digest(json.dumps([meta["url"], meta["source"], meta["template_sha256"], meta["body_sha256"]],
                                sort_keys=True).encode())
        async with self.keys.setdefault(key, asyncio.Lock()):
            started = time.monotonic()
            row = self.db.execute("SELECT * FROM attempts WHERE fingerprint=? ORDER BY id DESC LIMIT 1",
                                  (key,)).fetchone()
            if row and row["state"] == "SUCCESS":
                self.reused += 1
                self._window_event(meta, True, True, time.monotonic() - started)
                return json.loads(row["receipt"])["choices"][0]["message"]["content"]
            if row:
                if not self.retry_existing:
                    check(self.db.execute("SELECT 1 FROM decisions WHERE attempt=?", (row["id"],)).fetchone(),
                          f"Blocked attempt {row['id']}")
            parent = row["id"] if row else None
            # A manual allow-once decision authorizes just one additional send.
            retries = self.automatic_retries if (row and self.retry_existing) or not row else 0
            async with self.slots:
                for number in range(retries + 1):
                    check(not self.halted, "Build paused after an error")
                    attempt = dict(meta, retry_number=number, retry_limit=retries)
                    async with shared_slot(self.pools) as index:
                        check(not self.halted, "Build paused after an error")
                        attempt_id, result, error = await self._send_once(
                            client, req, key, attempt, parent, index)
                    if error:
                        retryable = self.retry_all_failures or isinstance(error, RETRY_ERRORS)
                        retry_after = None
                    else:
                        if classify(result) == "SUCCESS":
                            self._window_event(meta, True, False, time.monotonic() - started)
                            return result.json()["choices"][0]["message"]["content"]
                        retryable = self.retry_all_failures or result.status_code in RETRY_STATUS
                        retry_after = result.headers.get("retry-after")
                    if not retryable or number == retries:
                        self.halted = not self.continue_after_failure
                        self._window_event(meta, False, False, time.monotonic() - started,
                                           state=type(error).__name__ if error else classify(result))
                        if error:
                            raise error
                        raise RuntimeError(f"Attempt {attempt_id}: {classify(result)}")
                    parent = attempt_id
                    await asyncio.sleep(retry_delay(number, retry_after))

    def _window_event(self, meta, success, reused, elapsed, state=None):
        if meta["template"] == "temporal_entity_extraction_new":
            attempts = [dict(row) for row in self.db.execute(
                "SELECT id,state,http_status,elapsed,provider_id,error FROM attempts "
                "WHERE source=? AND template=? ORDER BY id",
                (meta["source"], meta["template"]))]
            self.window_events[meta["source"]] = dict(
                reused=reused, api_elapsed_seconds=elapsed,
                state=state or ("SUCCESS" if success else "FAILED"),
                template=meta["template"], template_sha256=meta["template_sha256"],
                attempts=attempts)

    async def _send_once(self, client, req, key, meta, parent, index):
        with self.db:
            cur = self.db.execute("""
                INSERT INTO attempts(fingerprint,run,parent,state,source,template,request,started,slot)
                VALUES (?,?,?,'SENDING',?,?,?,?,?)
            """, (key, self.run, parent, meta["source"], meta["template"],
                  json.dumps(meta, ensure_ascii=False), time.time(), index))
        start = time.monotonic()
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            result = await client.send(req)
        except BaseException as exc:
            with self.db:
                self.db.execute("UPDATE attempts SET state='NO_RECEIPT',elapsed=?,error=? WHERE id=?",
                                (time.monotonic()-start, type(exc).__name__, cur.lastrowid))
            if isinstance(exc, RETRY_ERRORS):
                return cur.lastrowid, None, exc
            self.halted = True
            raise
        finally:
            self.active -= 1
        raw = result.text
        auth = req.headers.get("authorization", "").removeprefix("Bearer ")
        provider_id = result.headers.get("x-request-id")
        if auth:
            raw = raw.replace(auth, "[REDACTED]")
            if provider_id:
                provider_id = provider_id.replace(auth, "[REDACTED]")
        with self.db:
            self.db.execute("""UPDATE attempts SET state=?,elapsed=?,http_status=?,
                            provider_id=?,receipt=? WHERE id=?""",
                            (classify(result), time.monotonic()-start, result.status_code,
                             provider_id, raw, cur.lastrowid))
        return cur.lastrowid, result, None
