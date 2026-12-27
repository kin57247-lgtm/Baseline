"""Offline cross-check of the ECT-QA GLM/Terra build and request ledger."""
import base64
import json
from collections import Counter

import networkx as nx
import numpy as np
from nano_vectordb.dbs import normalize

from .inputs import read, sha, require
from .supplement_terra import BASE, OUT, MODEL, LEDGER, output, receipt
from .run_build_ectqa656 import write_json
from experiments.graph_checks import GRAPH


def vectors(folder):
    v = read(folder / 'index/vdb_events.json')
    ids = [r['__id__'] for r in v['data']]
    return ids, np.frombuffer(base64.b64decode(v['matrix']), dtype=np.float32).reshape(len(ids), -1)


def audit():
    run = read(OUT/'run.json')
    require(run['status']=='completed' and run['mixed_build'], 'Build incomplete')
    for folder, key in [(BASE,'base_index_sha256'), (OUT,'index_sha256')]:
        for name, h in run[key].items():
            require(sha(folder/'index'/name)==h, name)
    ledger = output(OUT,'request_ledger.jsonl')
    require(sha(ledger)==run['ledger_sha256'] and sha(LEDGER)==run['base_ledger_sha256'], 'Ledger changed')
    lines = [json.loads(s) for s in ledger.read_text(encoding='utf8').splitlines()]
    glm = {r['window']:r for r in lines[:697]}
    terra = {r['window']:r for r in lines[697:]}
    require(len(lines)==710 and len(glm)==697 and len(terra)==13 and
            len({r['client_request_id'] for r in lines})==710, 'Duplicate requests')
    require(set(terra)=={k for k,r in glm.items() if r['status']=='refusal'},'Refusal list mismatch')
    g = nx.read_graphml(OUT/'index'/GRAPH)
    chunks = read(OUT/'index/kv_store_text_chunks.json')
    entries = read(OUT/'mixed_window_provenance.json')
    require(len(entries)==13 and {e['chunk_id'] for e in entries}==set(terra), 'Provenance')
    added = set()
    details = []
    for e in entries:
        k = e['chunk_id']
        t = terra[k]
        require(t==read(receipt(k)) and t['automatic_retries']==0 and t['http_status']==200 and
                t['actual_model']==MODEL and t['finish_reason']=='stop' and t['status']=='success' and
                t['request']['body']['messages']==glm[k]['request']['body']['messages'] and
                e['glm_request_id']==glm[k]['client_request_id']==t['glm_request_id'] and
                e['terra_request_id']==t['client_request_id'] and e['receipt_sha256']==sha(receipt(k)), k)
        ids = set(e['event_ids'])
        require(len(ids)==t['events'] and all(g.nodes[i]['source_id']==k for i in ids), k)
        added.update(ids)
        details.append(dict(window=k,document_id=e['document_id'],source_start=chunks[k]['source_start'],
                            source_end=chunks[k]['source_end'],events=len(ids),
                            nodes_with_neighbors=sum(g.degree(i)>0 for i in ids),
                            total_tokens=t['usage']['total_tokens']))
    old_ids, old = vectors(BASE)
    new_ids, new = vectors(OUT)
    require(set(new_ids)==set(g)==set(old_ids)|added and len(added)==350 and not set(old_ids)&added,'IDs')
    pos = {k:i for i,k in enumerate(new_ids)}
    saved = new[[pos[k] for k in old_ids]]
    exact = int(np.all(saved==old,axis=1).sum())
    normalized = int(np.all(saved==normalize(old),axis=1).sum())
    delta = float(np.max(np.abs(saved-old)))
    require(delta<1e-6 and (exact==len(old) or normalized==len(old)), 'Unexpected vector drift')
    uncovered = run['coverage_after']['windows_without_events']
    for k in uncovered:
        original = read(BASE/'journal'/(k+'.json'))
        require(glm[k]['status']=='success' and original['status']=='received', k)
        raw = original['response']
        require(json.loads(raw[raw.find('{'):raw.rfind('}')+1])['events']==[], k)
    old_graph = nx.read_graphml(BASE/'index'/GRAPH)
    require(set(old_graph)==set(old_ids) and all(old_graph.nodes[k]==g.nodes[k] for k in old_ids),'GLM nodes changed')
    edges = Counter(sum(k in added for k in pair) for pair in g.edges())
    report = dict(run_id=OUT.name,mixed_build=True,original_index_hashes_verified=True,
                  original_node_attributes_unchanged=True,glm_attempts=len(glm),terra_attempts=len(terra),
                  same_prompt_count=len(details),terra_retries=0,all_attempts=len(lines),
                  tokens_with_usage=sum((r['usage'] or {}).get('total_tokens',0) for r in lines),
                  attempts_without_usage=sum(not r['usage'] for r in lines),
                  old_vectors_exact=exact,old_vectors_match_native_normalization=normalized,
                  old_vectors_max_abs_change=delta,glm_only_edges=edges[0],cross_model_edges=edges[1],
                  terra_only_edges=edges[2],terra_nodes_with_neighbors=sum(g.degree(i)>0 for i in added),
                  glm_empty_windows=uncovered,supplement=details)
    write_json(OUT/'mixed_audit.json',report)
    print({k:v for k,v in report.items() if k!='supplement'})


if __name__=='__main__':
    audit()
