import asyncio
from datetime import datetime
import json
import time

import httpx2
from filelock import FileLock
from lightrag import LightRAG
from lightrag.operate import _rebuild_from_extraction_result

from experiments.ectqa import build
from experiments.ectqa.config import LEDGER, RUN, log
from experiments.ectqa.transport import credentials, slot, status


REQUEST_ID = "9215fd6c58815f728b011c89b88a3c667c140a2b52a8cd89671f3c9ce9e0d49b"
MISSING_CHUNK = "chunk-fdb2a4f08b7c0dd77e7511ba1d41472b"
MAX_RETRIES = 10


async def main():
    request_path = LEDGER / "requests" / f"{REQUEST_ID}.json"
    attempts_path = LEDGER / "retries" / f"{REQUEST_ID}.jsonl"
    with FileLock(RUN / "stage.lock", timeout=0):
        row = log.read(request_path)
        if row.get("status") != "OK" or row.get("request", {}).get("model") != "glm-5.3-flash":
            raise RuntimeError("Saved extraction request no longer matches the malformed GLM result")
        endpoint, key = credentials(False)
        if endpoint != row.get("endpoint"):
            raise RuntimeError("Saved endpoint differs from configured GLM endpoint")
        rag = LightRAG(**build.arguments(build.forbidden))
        await rag.initialize_storages()
        try:
            chunk = await rag.text_chunks.get_by_id(MISSING_CHUNK)
            if not chunk:
                raise RuntimeError("Missing text chunk for cached extraction")
            cache_keys = chunk.get("llm_cache_list") or []
            if not cache_keys:
                raise RuntimeError("Missing extraction cache key")
            cache_key = cache_keys[-1]
            cache_row = await rag.llm_response_cache.get_by_id(cache_key)
            if not cache_row:
                raise RuntimeError("Missing cached extraction response")
            attempts_path.parent.mkdir(parents=True, exist_ok=True)
            with httpx2.Client(
                transport=httpx2.HTTPTransport(retries=0),
                timeout=httpx2.Timeout(600),
                follow_redirects=False,
            ) as client:
                for attempt in range(1, MAX_RETRIES + 1):
                    record = {
                        "request_id": REQUEST_ID,
                        "retry_attempt": attempt,
                        "started_at": time.time(),
                    }
                    try:
                        data = log.encode(row["request"])
                        with slot():
                            response = client.post(
                                endpoint,
                                content=data.encode(),
                                headers={
                                    "Content-Type": "application/json",
                                    "Authorization": "Bearer " + key,
                                },
                            )
                        record["http_status"] = response.status_code
                        raw = response.text.replace(key, "[REDACTED]")
                        try:
                            receipt = json.loads(raw)
                        except ValueError:
                            receipt = raw
                        state = status(response.status_code, receipt)
                        record["status"] = state
                        record["receipt"] = receipt
                        record["ended_at"] = time.time()
                        valid_entities, valid_relations = {}, {}
                        content = ""
                        if state == "OK":
                            content = receipt["choices"][0]["message"].get("content") or ""
                            valid_entities, valid_relations = await _rebuild_from_extraction_result(
                                text_chunks_storage=rag.text_chunks,
                                extraction_result=content,
                                chunk_id=MISSING_CHUNK,
                                timestamp=int(time.time()),
                                chunk_data=chunk,
                            )
                        record["parsed_entities"] = len(valid_entities)
                        record["parsed_relations"] = len(valid_relations)
                        if state == "OK" and (valid_entities or valid_relations):
                            record["accepted"] = True
                        else:
                            record["accepted"] = False
                        with attempts_path.open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                        print(
                            f"retry {attempt}/{MAX_RETRIES}: {state}, parsed "
                            f"{len(valid_entities)} entities and {len(valid_relations)} relations",
                            flush=True,
                        )
                        if record["accepted"]:
                            cache_row["return"] = content
                            await rag.llm_response_cache.upsert({cache_key: cache_row})
                            await rag.llm_response_cache.index_done_callback()
                            row.update(
                                previous_status="OK_FORMAT_INVALID",
                                retry_history_file=attempts_path.relative_to(RUN).as_posix(),
                                retry_attempts=attempt,
                                receipt=receipt,
                                finish_reason=receipt["choices"][0].get("finish_reason"),
                                ended_at=time.time(),
                            )
                            log.write(request_path, row)
                            print("saved_parseable_extraction", flush=True)
                            return
                    except httpx2.HTTPError as exc:
                        record.update(
                            status="NO_RECEIPT",
                            error_type=type(exc).__name__,
                            ended_at=time.time(),
                            accepted=False,
                        )
                        with attempts_path.open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                        print(f"retry {attempt}/{MAX_RETRIES}: NO_RECEIPT ({type(exc).__name__})", flush=True)
            row.update(
                previous_status="OK_FORMAT_INVALID",
                retry_history_file=attempts_path.relative_to(RUN).as_posix(),
                retry_attempts=MAX_RETRIES,
            )
            log.write(request_path, row)
            print("retry_limit_exhausted_without_parseable_extraction", flush=True)
        finally:
            await rag.finalize_storages()


if __name__ == "__main__":
    asyncio.run(main())
