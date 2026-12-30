"""Follow-up only after reviewing a sealed source ledger."""
from itertools import groupby
import json

from .inputs import C, COMMON, digest, read, require, sha
from .controlled_build import EventRequests, event_prompt, request_body
from .usage import build_rows


class TerraRequests(EventRequests):
    @staticmethod
    def request(prompt):
        return dict(url=COMMON['model_roles']['online']['chat_completions_url'],
                    body=request_body('final_answer_or_global_reduce',prompt))


def groups(ledger):
    for key,rows in groupby(build_rows(ledger),lambda r:r['window']):
        yield key,list(rows)


def review(folder,chunks,cfg,*,retry=False):
    meta=read(folder/'run.json')
    ledger=folder/(folder.name+'_request_ledger.jsonl')
    config=folder/(folder.name+'_config.json')
    saved=read(config)
    saved.pop('followup',None)
    require(meta['task_id']==C['task_id'] and meta['run_id']==folder.name and
            meta['ledger_sha256']==sha(ledger) and meta['config_sha256']==sha(config) and
            (folder/'sealed.sha256').read_text(encoding='utf8').strip()==sha(folder/'run.json')+'  run.json'
            and cfg==saved,'Unverified source build')
    targets={}
    for key,(stored,rows) in zip(chunks,groups(ledger),strict=True):
        require(key==stored,'Window ledger order changed')
        last=rows[-1]
        prompt=event_prompt(chunks[key])
        terra=last.get('role')=='manual_terra_supplement'
        req=(TerraRequests if terra else EventRequests).request(prompt)
        require(last['request']==req and last['request_sha256']==digest(json.dumps(
            req,sort_keys=True,ensure_ascii=False)),'Source receipt mismatch')
        if terra or last['status']=='success':
            continue
        if retry and last['status']!='refusal':
            targets[key]=last['client_request_id']
        if not retry and last['status']=='refusal':
            raw=json.loads(last['provider_response'])
            code=str((raw.get('error') or {}).get('code'))
            choice=(raw.get('choices') or [{}])[0]
            require(code in ('1301','content_filter','content_policy_violation') or
                    (choice.get('message') or {}).get('refusal') or
                    choice.get('finish_reason') in ('content_filter','sensitive'),'No explicit refusal')
            targets[key]=last['client_request_id']
    require(targets,'No eligible GLM failures' if retry else 'No explicit GLM refusals')
    return dict(source_run=folder.name,ledger_sha256=sha(ledger),targets=targets,
                kind='manual_glm_retry' if retry else 'manual_terra_supplement',
                credential='build' if retry else 'online',mixed_build=meta['mixed_build'] or not retry)


class MixedRequests:
    def __init__(self,run,chunks,plan,send,log):
        self.by_prompt={digest(event_prompt(c)):k for k,c in chunks.items()}
        self.targets=plan['targets']
        source=run.parent/plan['source_run']
        ledger=source/(source.name+'_request_ledger.jsonl')
        self.prior={k:(rows[-1]['status'],rows[-1].get('content'),len(rows))
                    for k,rows in groups(ledger) if k not in self.targets}
        cls=TerraRequests if plan['credential']=='online' else EventRequests
        self.new=cls(run/'journal',{k:chunks[k] for k in self.targets},send,log=log)
        self.reused=self.new.reused

    async def __call__(self,prompt,**kwargs):
        key=self.by_prompt[digest(prompt)]
        if key in self.targets:
            return await self.new(prompt,**kwargs)
        status,content,count=self.prior[key]
        if status!='success':
            raise RuntimeError(f'{count} attempts, previous {status}')
        self.reused.add(key)
        return EventRequests.parse(content)
