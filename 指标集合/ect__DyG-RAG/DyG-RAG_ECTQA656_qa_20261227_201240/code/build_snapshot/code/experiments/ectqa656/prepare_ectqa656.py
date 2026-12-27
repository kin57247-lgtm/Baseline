"""Offline ECT release verification and synthetic native integration. No paid mode."""
import argparse
import importlib.metadata as meta
import json
import logging
import os
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from experiments.temporal583.job_progress import write_json
from .inputs import (C, CFG, COMMON, DATA, EXEC, HAND, HERE, METHOD, REPO, corpus, credential,
                     digest, manifest, questions, read, require, sha)
from .controlled_build import event_prompt, graph_options, query_params, request_body


def git(*args):
    return subprocess.check_output(['git','-c',f'safe.directory={REPO.as_posix()}',*args],cwd=REPO)


def release(out, *, build_only=False):
    hashes=manifest()
    for name in ('config.json','tasks.csv','verify.py'):
        require(sha(HAND/name)==hashes[name],name)
    cfg=read(HAND/'config.json')
    require(COMMON==cfg['common'] and METHOD==cfg['methods']['DyG-RAG'] and
            cfg['datasets']['ect384']==C['counts'] and C['task_id']=='ect__DyG-RAG' and
            any(t['task_id']==C['task_id'] and t['method']=='DyG-RAG' and
                t['dataset']==C['dataset']=='ect384' and t['questions']==656 for t in cfg['tasks']),
            'Wrong task or handoff parameters')
    require(EXEC['sdk_retries']==EXEC['application_retries']==COMMON['automatic_retries']==0 and
            (EXEC['build_workers'],EXEC['qa_workers'],EXEC['relationship_processes'],
             EXEC['windows_per_request'])==(2,1,1,1) and
            C['time_policy']['query_reference_date']=='static' and EXEC['build_retries']==10 and
            EXEC['credential_source']=='workspace_dotenv_then_environment',
            'Execution policy changed')
    commit=git('rev-parse','HEAD').decode().strip()
    require(commit==METHOD['commit'],'Unexpected upstream revision')
    # The full handoff verifier opens questions. Build jobs only check corpus inputs.
    if not build_only:
        log=subprocess.check_output([sys.executable,'-B','-X','utf8',str(HAND/'verify.py')])
        (out/'handoff_check.txt').write_bytes(log)
    (out/'graphrag.diff').write_bytes(git('diff','--binary','HEAD','--','graphrag'))
    files=[*HERE.glob('*.py'),*HERE.glob('*.ps1'),CFG, REPO/'experiments/graph_checks.py',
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
                input_sha256={p:hashes[p] for p in hashes if p.startswith('data/ect384/')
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


def prepare(out):
    from graphrag.prompt import PROMPTS
    docs,chunks=corpus()
    require(max(c['tokens'] for c in chunks.values())<=COMMON['actual_max_window_tokens'],'Window size')
    require(len(set(digest(event_prompt(c)) for c in chunks.values()))==len(chunks),'Prompt collision')
    build=out/'build_inputs'
    build.mkdir()
    write_json(build/'full_docs.json',docs)
    write_json(build/'text_chunks.json',chunks)
    dates=[d['metadata'].get('url_date') for d in docs.values() if d['metadata'].get('url_date')]
    write_json(build/'manifest.json',dict(task=C['task_id'],files={p.name:sha(p) for p in build.glob('*.json')},
               document_count=len(docs),window_count=len(chunks),time_policy=C['time_policy']))
    qs=questions()
    qa=out/'qa_inputs'
    qa.mkdir()
    (qa/'queries.jsonl').write_bytes((DATA/'queries.jsonl').read_bytes())
    require(sha(qa/'queries.jsonl')==manifest()['data/ect384/queries.jsonl'],'QA copy')
    return dict(documents=len(docs),windows=len(chunks),questions=len(qs),fixed_offsets_verified=len(chunks),
                max_window_tokens=max(c['tokens'] for c in chunks.values()),second_chunking=False,
                url_dates=len(dates),url_range=[min(dates),max(dates)],
                quarters=dict(Counter(d['metadata']['quarter'] for d in docs.values())),
                without_explicit_year=[q['query_id'] for q in qs if not re.search(r'(?<!\d)\d{4}(?!\d)',q['question'])],
                templates_sha256={k:digest(PROMPTS[k]) for k in
                    ('dynamic_event_units','time_entity_extraction','dynamic_QA')})


def offline_wire_checks():
    import httpx2 as httpx
    logging.getLogger('httpx2').setLevel(logging.WARNING)
    import openai
    import tiktoken
    trace={}
    encoder=tiktoken.get_encoding(COMMON['tokenizer'])
    for role in ('build','query_keywords','planning','final_answer_or_global_reduce'):
        stage='build' if role=='build' else 'online'
        url=COMMON['model_roles'][stage]['chat_completions_url']
        body=request_body(role,'Synthetic example only')
        captured=[]
        def respond(request):
            captured.append((str(request.url),json.loads(request.content)))
            return httpx.Response(429,json={'error':{'message':'simulation'}})
        with openai.OpenAI(api_key='mock',base_url=url.removesuffix('chat/completions'),
                           max_retries=EXEC['sdk_retries'],
                           http_client=httpx.Client(transport=httpx.MockTransport(respond))) as client:
            args=body.copy()
            if 'thinking' in args:
                args['extra_body']={'thinking':args.pop('thinking')}
            try:
                client.chat.completions.create(**args)
            except openai.RateLimitError:
                pass
        require(captured==[(url,body)],'Unexpected wire body or automatic retry: '+role)
        trace[role]=dict(url=url,params={k:v for k,v in body.items() if k!='messages'},
                         attempts=len(captured),proxy_tokens=len(encoder.encode(
                             json.dumps(body,ensure_ascii=False,sort_keys=True),disallowed_special=()))+32)
    return trace


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    def offline(event,args):
        # Windows asyncio uses a local socket pair to wake the event loop.
        if event=='socket.connect' and args[1][0] in ('127.0.0.1','::1'):
            return
        if event in ('socket.connect','socket.getaddrinfo'):
            raise RuntimeError('Network disabled for offline preparation')
    sys.addaudithook(offline)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
    require(os.environ.get('PYTHONHASHSEED')=='42','Use run_preflight.ps1')
    start=datetime.now().astimezone()
    out=REPO/'runs'/C['task_id']/('preflight_'+start.strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    print('Offline check:',out,flush=True)
    report=dict(task_id=C['task_id'],run_id=out.name,started=start.isoformat(),stage='preflight',
                external_requests=0,production_windows_submitted=0,production_queries_submitted=0,
                graph_options=graph_options(),execution=EXEC,official_experiment_started=False)
    try:
        report['release']=release(out)
        report['models']=models()
        report['inputs']=prepare(out)
        report['query_parameters']=vars(query_params())
        report['simulated_requests']=offline_wire_checks()
        report['credentials_present']={name:bool(credential(role))
                                      for role,name in EXEC['credentials'].items()}
        report['remote_checks']=dict(connectivity='unverified',billing_authorization='unverified',
                                     provider_quota='unverified',credential_validity='unverified')
        from .test_offline import run_tests
        import contextlib
        print('Local model and synthetic integration tests (mock timeout and rate limits)')
        with (out/'synthetic_test.log').open('w',encoding='utf-8') as log:
            handler=logging.StreamHandler(log)
            logging.getLogger().handlers=[handler]
            with contextlib.redirect_stderr(log),contextlib.redirect_stdout(log):
                report['tests']=run_tests()
            logging.getLogger().removeHandler(handler)
        report['local_status']='passed'
    except Exception as exc:
        report.update(local_status='failed',error_type=type(exc).__name__)
        raise
    finally:
        report['finished']=datetime.now().astimezone().isoformat()
        write_json(out/'preflight_report.json',report)
    (out/'checksums.sha256').write_text(''.join(
        f'{sha(p)}  {p.relative_to(out).as_posix()}\n' for p in sorted(out.rglob('*')) if p.is_file()),
        encoding='utf-8')
    print('Offline checks passed:',out)
    print('Configured credentials present:',report['credentials_present'])
    print('No external model calls. Billing, API and quota checks remain open.')


if __name__=='__main__':
    main()
