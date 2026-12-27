"""Synthetic GLM transport tests. No real credentials or corpus."""
import asyncio
from collections import Counter
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx2 as httpx

from .controlled_build import EventRequests, event_prompt
from .inputs import adapt, read
from . import run_build_ectqa656 as job


def receipt(content):
    return httpx.Response(200,json={'id':'mock','usage':{'total_tokens':5},
        'choices':[{'message':{'content':content},'finish_reason':'stop'}]})


async def no_wait(delay):
    await asyncio.sleep(0)


class BuildTests(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.run=self.root/'mock'
        self.run.mkdir()
        self.text=['Microsoft opened an office in London.', 'Failed sample.',
                   'Microsoft hired employees in London.', 'Microsoft sells software.']
        self.docs,self.chunks=adapt(
            [dict(document_id=str(i),title='Demo',text=t) for i,t in enumerate(self.text)],
            [dict(chunk_id=f'example {i}',document_id=str(i),start=0,end=len(t),text=t)
             for i,t in enumerate(self.text)])
        self.calls=Counter()
        self.ids=set()
        self.prompts={event_prompt(c):i for i,c in enumerate(self.chunks.values())}

    async def handle(self,r):
        self.assertEqual(str(r.url),job.MODEL['chat_completions_url'])
        body=json.loads(r.content)
        self.assertEqual(body['model'],'glm-5.3-flash')
        self.assertEqual(body['thinking'],{'type':'enabled'})
        self.assertEqual(body['max_tokens'],65536)
        i=self.prompts[body['messages'][0]['content']]
        self.calls[i]+=1
        self.ids.add(r.headers['X-Client-Request-Id'])
        if i==1:
            return httpx.Response(502,json={'error':{'code':'server_error'}})
        if i==0 and self.calls[i]==1:
            return httpx.Response(429,headers={'Retry-After':'3'})
        if i==2 and self.calls[i]==1:
            return receipt('not JSON')
        content={'events':[dict(sentence=self.text[i],time=['2021-01-01',None,'2021-01-02',None][i])]}
        return receipt(json.dumps(content))

    def test_real_entry_with_mock_transport(self):
        execute=job.execute
        progress_class=job.JobProgress
        async def mocked(*args):
            return await execute(*args,transport=httpx.MockTransport(self.handle),sleep=no_wait)
        with patch.dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1'), \
             patch.object(job,'audit',return_value=(self.docs,self.chunks,{'test':True})), \
             patch.object(job,'execute',mocked), \
             patch.object(job,'JobProgress',lambda run,stem,total:progress_class(run,stem,4)):
            job.build(self.run,True,'secret-test-token')
        self.assertEqual(self.calls,{0:2,1:11,2:2,3:1})
        self.assertEqual(len(self.ids),16)
        metrics=read(job.output(self.run,'metrics.json'))
        self.assertEqual(metrics['status'],'completed_with_failures')
        self.assertEqual(metrics['processed'],4)
        self.assertEqual(metrics['graph_checks']['edges'],1)
        self.assertEqual(metrics['ledger']['windows_failed'],1)
        self.assertEqual(read(job.output(self.run,'failures.json'))[0]['attempts'],11)
        ledger=job.output(self.run,'request_ledger.jsonl').read_text(encoding='utf8')
        self.assertEqual(len(ledger.splitlines()),16)
        self.assertNotIn('secret-test-token',ledger)
        self.assertNotIn('Authorization',ledger)
        self.assertTrue((self.run/'index/graph_event_dynamic_graph.graphml').is_file())

    def test_interrupt_resume_without_reset(self):
        async def pause(delay):
            self.assertEqual(delay,3)
            raise asyncio.CancelledError()
        async def check():
            async with httpx.AsyncClient(transport=httpx.MockTransport(self.handle)) as client:
                send=job.sender(client,'test-secret')
                prompt=event_prompt(self.chunks['example 0'])
                first=EventRequests(self.run,self.chunks,send,sleep=pause)
                with self.assertRaises(asyncio.CancelledError):
                    await first(prompt)
                resumed=EventRequests(self.run,self.chunks,send,sleep=no_wait)
                await resumed(prompt)
                await resumed(prompt)
                self.assertEqual(self.calls[0],2)
                self.assertEqual(resumed.reused,{'example 0'})
                rec=read(self.run/'example 0.json')
                self.assertEqual([a['attempt'] for a in rec['attempts']],[1,2])
        asyncio.run(check())

    def test_pending_and_refusal(self):
        async def interrupted(*args):
            raise asyncio.CancelledError()
        async def check():
            cb=EventRequests(self.run,self.chunks,interrupted,sleep=no_wait)
            prompt=event_prompt(self.chunks['example 1'])
            with self.assertRaises(asyncio.CancelledError):
                await cb(prompt)
            async with httpx.AsyncClient(transport=httpx.MockTransport(
                    lambda r:httpx.Response(400,json={'error':{'code':'1301'}}))) as client:
                cb=EventRequests(self.run,self.chunks,job.sender(client,'fake'),sleep=no_wait)
                with self.assertRaisesRegex(RuntimeError,'pending'):
                    await cb(prompt)
                with self.assertRaisesRegex(RuntimeError,'refusal'):
                    await cb(event_prompt(self.chunks['example 3']))
                self.assertEqual(len(read(self.run/'example 3.json')['attempts']),1)
        asyncio.run(check())


if __name__=='__main__':
    unittest.main()
