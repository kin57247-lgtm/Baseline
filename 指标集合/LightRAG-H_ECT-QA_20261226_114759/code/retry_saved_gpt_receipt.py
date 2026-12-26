from datetime import datetime
import json

import httpx2
from filelock import FileLock

from experiments.ectqa.config import LEDGER, RUN, log
from experiments.ectqa.transport import credentials, slot, status


REQUEST_ID = "d35faa719d76abaf208fdb57aa8bcbf9c8d6607a470c4d66321b0359e3d2c289"
MAX_RETRIES = 10


def main():
    request_path = LEDGER / "requests" / f"{REQUEST_ID}.json"
    attempts_path = LEDGER / "retries" / f"{REQUEST_ID}.jsonl"
    with FileLock(RUN / "stage.lock", timeout=0):
        row = log.read(request_path)
        if row.get("status") == "OK":
            print("already_ok", REQUEST_ID, flush=True)
            return
        if row.get("status") != "NO_RECEIPT" or row.get("request", {}).get("model") != "gpt-5.6-terra":
            raise RuntimeError("Retry target is not the expected saved GPT/Terra NO_RECEIPT")
        endpoint, key = credentials(True)
        if endpoint != row.get("endpoint"):
            raise RuntimeError("Saved endpoint differs from configured GPT/Terra endpoint")
        attempts_path.parent.mkdir(parents=True, exist_ok=True)
        with httpx2.Client(
            transport=httpx2.HTTPTransport(retries=0),
            timeout=httpx2.Timeout(600),
            follow_redirects=False,
        ) as client:
            for attempt in range(1, MAX_RETRIES + 1):
                rec = {
                    "request_id": REQUEST_ID,
                    "retry_attempt": attempt,
                    "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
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
                    rec["http_status"] = response.status_code
                    raw = response.text.replace(key, "[REDACTED]")
                    try:
                        receipt = json.loads(raw)
                    except ValueError:
                        receipt = raw
                    state = status(response.status_code, receipt)
                    rec.update(
                        status=state,
                        ended_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                        receipt=receipt,
                    )
                    with attempts_path.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                    print(f"retry {attempt}/{MAX_RETRIES}: {state} (HTTP {response.status_code})", flush=True)
                    if state == "OK":
                        row.update(
                            retry_history_file=attempts_path.relative_to(RUN).as_posix(),
                            retry_attempts=attempt,
                            previous_status="NO_RECEIPT",
                            status="OK",
                            http_status=response.status_code,
                            receipt=receipt,
                            finish_reason=receipt["choices"][0].get("finish_reason"),
                            ended_at=rec["ended_at"],
                        )
                        log.write(request_path, row)
                        print("saved_successful_receipt", flush=True)
                        return
                except httpx2.HTTPError as exc:
                    rec.update(
                        status="NO_RECEIPT",
                        error_type=type(exc).__name__,
                        ended_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                    )
                    with attempts_path.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                    print(f"retry {attempt}/{MAX_RETRIES}: NO_RECEIPT ({type(exc).__name__})", flush=True)
        row.update(
            retry_history_file=attempts_path.relative_to(RUN).as_posix(),
            retry_attempts=MAX_RETRIES,
            previous_status="NO_RECEIPT",
        )
        log.write(request_path, row)
        print("retry_limit_exhausted", flush=True)


if __name__ == "__main__":
    main()
