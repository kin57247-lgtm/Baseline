"""One row per physical attempt, including timeouts. Provider totals are never imputed."""
import csv
import json
from .inputs import require, read


def build_rows(ledger):
    with ledger.open(encoding='utf8') as f:
        for line in f:
            yield json.loads(line)


def all_rows(run):
    yield from build_rows(run/'ledger/build.jsonl')
    for p in sorted((run/'ledger').glob('*.json')):
        yield read(p)


def write_usage(path,rows):
    tmp=path.with_suffix('.csv.tmp')
    seen=set()
    with tmp.open('w',encoding='utf8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('stage role sample_id request_id previous_request_id attempt retries manual_resend provider_id request_sha256 timestamp model actual_model status http_status latency_ms prompt_tokens completion_tokens total_tokens error cache_hit'.split())
        for r in rows:
            rid=r['client_request_id']
            require(rid and rid not in seen,'Duplicate request ID')
            seen.add(rid)
            usage=r.get('usage') or {}
            values=['build' if 'window' in r else 'online', r.get('role','event_extraction'),
                    r.get('window',r.get('query_id')),rid,r.get('previous_request_id'),
                    r['attempt'],r['retries'],r.get('manual_resend',False),
                    r.get('provider_request_id'),r['request_sha256'],r.get('timestamp',r.get('timestamp_utc')),
                    r['request']['body']['model'],r.get('actual_model'),r['status'],r['http_status'],
                    r['latency_ms'],usage.get('prompt_tokens'),usage.get('completion_tokens'),
                    usage.get('total_tokens'),r.get('failure',r.get('error')),False]
            writer.writerow(['null' if x is None else x for x in values])
    tmp.replace(path)
    return len(seen)
