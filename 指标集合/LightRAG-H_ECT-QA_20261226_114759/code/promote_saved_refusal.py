import asyncio
import json
import time

from filelock import FileLock
from lightrag import LightRAG

from experiments.ectqa import build
from experiments.ectqa.config import LEDGER, RUN, log


REQUEST_ID = "9215fd6c58815f728b011c89b88a3c667c140a2b52a8cd89671f3c9ce9e0d49b"
CHUNK_ID = "chunk-fdb2a4f08b7c0dd77e7511ba1d41472b"


async def main():
    request_path = LEDGER / "requests" / f"{REQUEST_ID}.json"
    retry_path = LEDGER / "retries" / f"{REQUEST_ID}.jsonl"
    with FileLock(RUN / "stage.lock", timeout=0):
        row = log.read(request_path)
        retries = [json.loads(line) for line in retry_path.read_text(encoding="utf-8").splitlines()]
        refused = [item for item in retries if item.get("status") == "REFUSED"]
        if not refused:
            raise RuntimeError("No saved explicit refusal to promote")
        last = refused[-1]
        receipt = last["receipt"]
        if last.get("http_status") != 400 or str((receipt.get("error") or {}).get("code")) != "1301":
            raise RuntimeError("Retry result does not match the configured refusal classifier")
        row["original_receipt"] = row.get("receipt")
        row.update(
            previous_status="OK_FORMAT_INVALID",
            retry_history_file=retry_path.relative_to(RUN).as_posix(),
            retry_attempts=len(retries),
            status="REFUSED",
            http_status=last["http_status"],
            receipt=receipt,
            started_at=last["started_at"],
            ended_at=last["ended_at"],
        )
        log.write(request_path, row)

        rag = LightRAG(**build.arguments(build.forbidden))
        await rag.initialize_storages()
        try:
            chunk = await rag.text_chunks.get_by_id(CHUNK_ID)
            if not chunk:
                raise RuntimeError("Missing chunk whose malformed cache must be removed")
            cache_keys = chunk.get("llm_cache_list") or []
            if not cache_keys:
                raise RuntimeError("Missing extraction cache key")
            await rag.llm_response_cache.delete(cache_keys)
            await rag.llm_response_cache.index_done_callback()
        finally:
            await rag.finalize_storages()
        print("saved_refusal_and_cleared_bad_cache", REQUEST_ID, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
