"""Offline TimeQA release verification and synthetic native integration. No paid mode."""
import argparse
import importlib.metadata as meta
import json
import logging
import os
import ast
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from experiments.temporal583.job_progress import write_json
from .inputs import (C, CFG, COMMON, DATA, EXEC, HAND, HERE, METHOD, REPO, corpus, credential, offline_tokenizer,
                     digest, manifest, questions, read, require, sha)
from .controlled_build import event_prompt, graph_options, query_params, request_body


def git(*args):
    return subprocess.check_output(['git','-c',f'safe.directory={REPO.as_posix()}',*args],cwd=REPO)


def release(out, *, build_only=False):
    offline_tokenizer()
    hashes=manifest()
    for name in ('config.json','tasks.csv','verify.py'):
        require(sha(HAND/name)==hashes[name],name)
    cfg=read(HAND/'config.json')
    require(cfg['protocol']==C['protocol'] and COMMON==cfg['common'] and METHOD==cfg['methods']['DyG-RAG'] and
            cfg['datasets']['timeqa3159']==C['counts'] and C['task_id']=='timeqa__DyG-RAG' and
            any(t['task_id']==C['task_id'] and t['method']=='DyG-RAG' and
                t['dataset']==C['dataset']=='timeqa3159' and t['questions']==2613 for t in cfg['tasks']),
            'Wrong task or handoff parameters')
    require(EXEC['sdk_retries']==COMMON['automatic_retries']==0 and
            EXEC['application_retries']==EXEC['build_retries']==10 and
            EXEC['retry_delays_seconds']==list(range(2,21,2)) and EXEC['protocol_deviation'] and
            (EXEC['build_workers'],EXEC['qa_workers'],EXEC['relationship_processes'],
             EXEC['windows_per_request'])==(2,1,1,1) and
            C['time_policy']['query_reference_date']=='static' and
            EXEC['credential_source']=='workspace_dotenv_then_environment',
            'Execution policy changed')
    for role,expected in [('build','glm-5.3-flash'),('online','gpt-6.1-terra')]:
        from urllib.parse import urlsplit
        spec=COMMON['model_roles'][role]
        url=urlsplit(spec['chat_completions_url'])
        require(url.scheme=='https' and url.hostname and not url.username and not url.query
                and not url.fragment and url.path.endswith('/chat/completions'),'Invalid endpoint')
        require(spec['model']==expected and spec['reasoning_effort']=='low','Model mismatch')
    commit=git('rev-parse','HEAD').decode().strip()
    require(commit==METHOD['commit'],'Unexpected upstream revision')
    defaults={}
    for fn,cls in [('graphrag/base.py','QueryParam'),('graphrag/graphrag.py','GraphRAG')]:
        for node in ast.parse(git('show',commit+':'+fn)).body:
            if isinstance(node,ast.ClassDef) and node.name==cls:
                for item in node.body:
                    if isinstance(item,ast.AnnAssign) and item.target.id in METHOD:
                        defaults[item.target.id]=ast.literal_eval(item.value)
    write_json(out/'upstream_defaults.json',defaults)
    # The full handoff verifier opens questions. Build jobs only check corpus inputs.
    if not build_only:
        log=subprocess.check_output([sys.executable,'-B','-X','utf8',str(HAND/'verify.py')])
        (out/'handoff_check.txt').write_bytes(log)
    (out/'graphrag.diff').write_bytes(git('diff','--binary','HEAD','--','graphrag'))
    files=[*HERE.glob('*.md'),*HERE.glob('*.py'),*HERE.glob('*.ps1'),CFG, REPO/'experiments/graph_checks.py',
           *(REPO/'graphrag').rglob('*.py')]
    files.extend(HERE.parent/'temporal583'/n for n in
                 ['config_loader.py','embedding.py','fixed_window_adapter.py','job_progress.py'])
    files.append(HERE.parent/'temporal583/qa_resume.py')
    inventory={p.relative_to(REPO).as_posix():sha(p) for p in sorted(files)}
    write_json(out/'code_sha256.json',inventory)
    for rel in inventory:
        if rel.startswith('experiments/'):
            path=out/'code'/rel
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes((REPO/rel).read_bytes())
    require(git('diff','HEAD','--','graphrag/prompt.py')==b'','Prompt source differs')
    dist={d.metadata['Name']:d.version for d in meta.distributions() if d.metadata['Name']}
    (out/'requirements.lock.txt').write_text(
        ''.join(f'{k}=={v}\n' for k,v in sorted(dist.items())),encoding='utf-8')
    ref=COMMON['model_roles']['embedding']['reference_encoding_environment']
    versions={p:meta.version(p) for p in ['torch','transformers','sentence-transformers','numpy',
                                          'tiktoken','openai','networkx','nano-vectordb']}
    require(versions['tiktoken']==COMMON['tiktoken_version'],'Tokenizer version')
    return dict(commit=commit,code_sha256=sha(out/'code_sha256.json'),patch_sha256=sha(out/'graphrag.diff'),
                python=sys.version,executable=sys.executable,versions=versions,
                version_differences={k:v for k,v in versions.items() if k in ref and v!=ref[k]},
                input_sha256={p:hashes[p] for p in hashes if p.startswith('data/timeqa3159/')
                              and not (build_only and p.endswith('/queries.jsonl'))},
                config_sha256=sha(CFG),manifest_sha256=sha(HAND/'manifest.json'))


def models():
    cache=C['models']
    emb=COMMON['model_roles']['embedding']
    require(cache['embedding']==dict(emb,max_seq_length=8192,local_path=str(
        REPO.parent/'models/BAAI/bge-m3'/emb['revision']).replace('\\','/')),'Embedding settings')
    folder=Path(cache['embedding']['local_path'])
    files={'pytorch_model.bin':emb['pytorch_model_bin_sha256'],
           '1_Pooling/config.json':emb['pooling_config_sha256']}
    require(not (folder/'model.safetensors').exists() and not list(folder.glob('*.index.json')),
            'Unexpected alternate weight files')
    for name,h in files.items():
        require(sha(folder/name)==h,name)
    pool=read(folder/'1_Pooling/config.json')
    require(pool['pooling_mode_cls_token'] is True and not any(
        v for k,v in pool.items() if k.startswith('pooling_mode_') and k!='pooling_mode_cls_token'),
        'Expected dense CLS')
    info={'embedding':dict(path=str(folder),revision=emb['revision'],hashes=files)}
    opt=graph_options()
    for role,spec in zip(('ce','ner'),METHOD['auxiliary_models'],strict=True):
        local=opt['ce_model'].replace('/','_') if role=='ce' else opt['ner_model_name']
        folder=Path(opt['model_path'])/local
        p=folder/'pinned_manifest.json'
        require(sha(p)==cache[role+'_manifest_sha256'],role+' manifest')
        record=read(p)
        require(all(record[k]==v for k,v in spec.items()),role+' revision')
        for name,item in record['files'].items():
            require(sha(folder/name)==item['sha256'],role+' '+name)
        info[role]=dict(path=str(folder),revision=spec['revision'],manifest=sha(p),
                        files_verified=len(record['files']))
    return info


def check_inputs():
    import tiktoken
    from transformers import AutoTokenizer
    docs,chunks=corpus()
    qs=questions()
    enc=tiktoken.get_encoding(COMMON['tokenizer'])
    size=sum(len(enc.encode(d['content'],disallowed_special=())) for d in docs.values())
    require(size==1602061 and sum(c['tokens'] for c in chunks.values())==1651561,'Token totals')
    require(len({digest(event_prompt(c)) for c in chunks.values()})==len(chunks),'Repeated prompt')
    tokenizer=AutoTokenizer.from_pretrained(C['models']['embedding']['local_path'],
        local_files_only=True,trust_remote_code=False,use_fast=True)
    def maximum(texts):
        return max(len(ids) for ids in tokenizer(texts,truncation=False,add_special_tokens=True,
                                                  verbose=False)['input_ids'])
    maxima=[maximum([c['content'] for c in chunks.values()]),maximum([q['question'] for q in qs])]
    require(max(maxima)<=8192,'BGE token limit')
    return dict(counts=C['counts'],distinct_questions=len(set(q['question'] for q in qs)),
                max_bge_window=maxima[0],max_bge_question=maxima[1],source_date=None)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true',help='Local models, artificial corpus, simulated HTTP only')
    args=cli.parse_args()
    def offline(name,args):
        if name=='socket.connect' and args[1][0] in ('127.0.0.1','::1'):
            return
        if name in ('socket.connect','socket.getaddrinfo'):
            raise RuntimeError('External network disabled for preflight')
    sys.addaudithook(offline)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
    require(os.environ.get('PYTHONHASHSEED')=='42','Use run_preflight.ps1')
    out=REPO/'runs'/C['task_id']/('preflight_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    print('Offline check:',out,flush=True)
    info=release(out)
    checked=models()
    inputs=check_inputs()
    bodies={role:request_body(role,'synthetic') for role in
            ('build','query_keywords','final_answer_or_global_reduce')}
    require(bodies['build']['model']=='glm-5.3-flash' and bodies['build']['temperature']==0 and bodies['build']['max_tokens']==65536,'GLM params')
    for role,limit in [('query_keywords',8192),('final_answer_or_global_reduce',65536)]:
        require(bodies[role]['model']=='gpt-6.1-terra' and not set(bodies[role]).intersection({'temperature','top_p','thinking','max_tokens'})
                and bodies[role]['max_completion_tokens']==limit,'Terra params')
    report=dict(task_id=C['task_id'],release=info,models=checked,inputs=inputs,
        request_examples=bodies,execution=EXEC,params=vars(query_params()),graph_options=graph_options(),
        credentials_present={k:bool(credential(k)) for k in EXEC['credentials']},external_calls=0)
    if args.smoke:
        logging.getLogger('httpx2').setLevel(logging.WARNING)
        from .test_offline import run_tests
        report['tests']=run_tests()
    write_json(out/'preflight.json',report)
    print('PASS',inputs,'credentials present',report['credentials_present'],'external calls 0')


if __name__=='__main__':
    main()
