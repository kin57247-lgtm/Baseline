"""V3 online/freeze/scoring integration and exact-literal protocol regressions."""
import json
from contextlib import ExitStack
import hashlib
from pathlib import Path
import unittest
from unittest.mock import AsyncMock,patch

import test_temporal583_online as online_fixture
from temporal583_runtime.graph_bundle import read_json,save_json
from temporal583_runtime.online import generate, QueryTrace, decode_sources
from temporal583_runtime.online_protocol import protocol_module
from temporal583_runtime.online_scoring import forbid_gold,freeze,score_and_report
from temporal583_runtime.v3_inputs import PROFILE
from temporal583_runtime.v3_online import RULES,PROTOCOL,OUT_NAME
from temporal583_runtime.source_metadata import (source_metadata_rows, render_source_metadata,
    metadata_trace_matches, metadata_inventory)
from temporal583_runtime.llm import StageError, capacity_check, proxy_tokens
from temporal583_runtime.source_coverage import coverage_rows, coverage_summary


class V3OnlineTests(unittest.IsolatedAsyncioTestCase):
    setUp=online_fixture.OnlineTests.setUp
    prepare=online_fixture.OnlineTests.prepare
    native_output=staticmethod(online_fixture.OnlineTests.native_output)
    ok=online_fixture.OnlineTests.ok
    ready=online_fixture.OnlineTests.ready
    transport=online_fixture.OnlineTests.transport

    async def test_v3_native_qa_freeze_and_shared_score_adapter(self):
        await self.ready()
        # Populate the synthetic graph's public metadata before online use; real
        # V3 preflight verifies these fields on all381 indexed windows.
        chunks=read_json(self.graph/'index/kv_store_text_chunks.json')
        for chunk in chunks.values():
            for source in chunk['source_mappings']:
                source['public_metadata'].update(source='Synthetic News',published_at='2024-01-09T12:00:00+00:00')
        save_json(self.graph/'index/kv_store_text_chunks.json',chunks)
        graph_manifest=read_json(self.graph/'build_manifest.json')
        from temporal583_runtime.build import sha
        graph_manifest['index_sha256']['kv_store_text_chunks.json']=sha(self.graph/'index/kv_store_text_chunks.json')
        save_json(self.graph/'build_manifest.json',graph_manifest)
        with forbid_gold(),patch('temporal583_runtime.online.asyncio.sleep',new=AsyncMock()):
            predictions=await generate(self.run,self.config,graph=self.graph,
                queries=self.queries,allow_subset=True,transport=self.transport(),
                corpus_profile=PROFILE,rules_file=RULES,include_source_metadata=True)
            self.assertEqual(predictions[0]['corpus_profile'],PROFILE)
            self.assertEqual(len(predictions[0]['request_reference']),2)
            row=predictions[0];trace=row['delivery_trace']
            self.assertTrue(row['source_metadata_verified_against_raw_request'])
            self.assertTrue(metadata_trace_matches(trace,row['ordered_delivered_evidence']))
            request=read_json(row['raw_response_ref'])
            system=request['request']['messages'][0]['content']
            self.assertIn(trace['native_context'],system)
            self.assertIn(trace['context'],system)
            self.assertIn('2024-01-09T12:00:00+00:00',system)
            self.assertIn('Synthetic News',system)
            self.assertEqual(request['capacity']['evidence_proxy_tokens'],proxy_tokens(trace['context']))
            self.assertGreater(proxy_tokens(trace['context']),proxy_tokens(trace['native_context']))
            self.assertEqual(len(trace['source_metadata']),len(row['ordered_delivered_evidence']))
            out=freeze(self.run,predictions,self.queries,denominator=1,rules_file=RULES,output_name=OUT_NAME)
            frozen=json.loads((out/'predictions_frozen.jsonl').read_text())
            self.assertTrue(frozen['source_metadata_verified_against_raw_request'])
            # A saved annotation must never hide tampering of the HTTP request.
            request['request']['messages'][0]['content']=system.replace(trace['source_metadata_section'],'')
            save_json(Path(row['raw_response_ref']),request)
            with self.assertRaisesRegex(ValueError,'metadata does not match'):
                freeze(self.run,predictions,self.queries,denominator=1,rules_file=RULES,output_name='tampered')
            request['request']['messages'][0]['content']=system
            save_json(Path(row['raw_response_ref']),request)
        rules=read_json(out/'rules_frozen.json')
        self.assertEqual(rules['protocol_id'],'thrag_temporal583_golddocunion305_v3')
        plan=read_json(self.run/'experiment_plan.json')
        self.assertEqual(plan['profile'],PROFILE)
        plan['scoring_protocol_file']=str(PROTOCOL);save_json(self.run/'experiment_plan.json',plan)
        save_json(self.graph/'cache_audit/cache_audit.json',{'seeds':{}})
        save_json(self.graph/'build_timings.json',{'scope':'synthetic','build_driver_wall_seconds':0})
        graph_manifest=read_json(self.graph/'build_manifest.json')
        graph_manifest['extraction_model_counts']={'fixture-model':1}
        save_json(self.graph/'build_manifest.json',graph_manifest)
        gold=[{**self.queries[0],'answer':'Yes','question_type':'temporal_query','evidence_list':[]}]
        gold_path=self.root/'synthetic_gold.jsonl';gold_path.write_text(json.dumps(gold[0])+'\n')
        official=self.root/'synthetic_official.json'
        official.write_text(json.dumps([{k:v for k,v in gold[0].items() if k!='question_id'}]))
        documents=self.root/'synthetic_docs.jsonl';documents.write_text('')
        scorer=protocol_module('reassess_temporal583')
        # Use synthetic documents at the same scorer boundary as the305 validator;
        # official data is never used as test Gold.
        with patch.object(scorer,'load_scoring_documents',return_value=[]) as doc_loader:
            result=score_and_report(self.run,out,gold_path=gold_path,official_questions=official,
                documents_path=documents,protocol_text_path=PROTOCOL)
        self.assertEqual(doc_loader.call_args.args[0],documents)
        self.assertEqual(result['report_schema'],'HGR_TEMPORAL583_PROTOCOL_REPORT_V3')
        self.assertEqual(result['answers']['main']['exact_match'],1)
        retrieval=result['retrieval_delivery_and_efficiency']
        self.assertIn('fixed_583_cohort_coverage',retrieval)
        self.assertIn('literal_fact_recall_whitespace_normalized',retrieval['metrics'])
        self.assertEqual(result['evaluation_model_api_calls'],0)
        self.assertTrue((out/'source_coverage_per_question.csv').is_file())
        self.assertEqual(result['source_document_coverage_diagnostic']['groups']['all']['questions'],1)


class PublicSourceTests(unittest.TestCase):
    def objects(self):
        objects=[]
        for i in range(2):
            text=f'Article {i}, "quoted"\n中文😀.'
            source={'doc_id':f'd{i}','corpus_index':i,'url':f'synthetic://{i}',
                'char_start':0,'char_end':len(text),
                'public_metadata':{'title':f'Title {i}','source':'Synthetic News',
                    'published_at':f'2024-01-0{i+1}T12:00:00+00:00'}}
            objects.append({'chunk_id':f'c{i}','source':source,'raw_text':text,
                'serialized_request_locator':{'source_row':i+1}})
        return objects

    def test_multiple_sources_have_exact_row_mapping_and_public_fields_only(self):
        objects=self.objects();objects[0]['source']['public_metadata']['answer']='FORBIDDEN_GOLD_FIELD'
        objects[0]['source']['public_metadata']['evidence_list']=['FORBIDDEN_REFERENCE']
        rows=source_metadata_rows(objects);section=render_source_metadata(rows)
        self.assertNotIn('FORBIDDEN',section)
        self.assertEqual([r['source_row'] for r in rows],[1,2])
        for row,obj in zip(rows,objects):
            self.assertEqual(row['source_text_sha256'],hashlib.sha256(obj['raw_text'].encode()).hexdigest())
            self.assertIn(obj['source']['public_metadata']['published_at'],section)
            self.assertIn(obj['source']['url'],section)
        bad=self.objects();bad[0]['source']['public_metadata']['published_at']=None
        with self.assertRaisesRegex(ValueError,'public published_at'):
            source_metadata_rows(bad)

    def test_metadata_does_not_change_native_order_text_or_budget(self):
        objects=self.objects()
        chunks={o['chunk_id']:{'content':o['raw_text'],'source_mappings':[o['source']]} for o in objects}
        from hypergraphrag import operate
        from hypergraphrag.utils import list_of_list_to_csv
        import asyncio
        from types import SimpleNamespace
        table='id,\tcontent\n'+'\n'.join(f'{i+1},\t{o["raw_text"]}' for i,o in enumerate(objects))
        native='-----Sources-----\n```csv\n'+table+'\n```\n'
        trace=QueryTrace(chunks,include_source_metadata=True)
        local=list_of_list_to_csv([['id','content']]+[[i,o['raw_text']] for i,o in enumerate(objects)])
        async def fake_context(*args,**kwargs):
            operate.combine_contexts(['',''],['',''],[local,local])
            return native
        storage=SimpleNamespace(query=AsyncMock(return_value=[]))
        rag=SimpleNamespace(entities_vdb=storage,hyperedges_vdb=SimpleNamespace(query=AsyncMock(return_value=[])))
        with patch.object(operate,'_build_query_context',fake_context), \
             patch.object(operate,'combine_contexts',return_value=('','',table)), ExitStack() as stack:
            trace.install(rag,stack)
            result=asyncio.run(operate._build_query_context())
            self.assertEqual(result,native+render_source_metadata(source_metadata_rows(trace.objects)))
        decoded,_=decode_sources(table,chunks,[o['raw_text'] for o in objects])
        self.assertEqual(decoded,trace.objects)
        self.assertEqual([o['raw_text'] for o in trace.objects],[o['raw_text'] for o in objects])
        self.assertTrue(metadata_trace_matches({
            'native_context':native,'context':result,'source_table':table,
            'source_metadata_schema':'HGR_SELECTED_SOURCE_PUBLIC_METADATA_V1',
            'source_metadata':trace.metadata_rows,'source_metadata_section':trace.metadata_section},trace.objects))
        self.assertEqual(metadata_inventory(chunks)['documents'],2)

    def test_coverage_diagnostic_lists_missing_reports_without_treating_unknown_as_empty(self):
        predictions=[{'question_id':i,'query':f'Q{i}','prediction_status':'OK','abstention':True} for i in range(3)]
        gold=[{'question_id':i,'evidence_list':[{'url':'a','title':'A'},{'url':'b','title':'B'}]} for i in range(3)]
        metrics=[{'question_id':i,'delivered_doc_order':order} for i,order in enumerate([[],['a'],None])]
        rows=coverage_rows(predictions,metrics,gold)
        self.assertEqual([r['coverage_state'] for r in rows],['NO_REFERENCE_DOCUMENT_HIT','PARTIAL_REFERENCE_DOCUMENTS','NA'])
        self.assertEqual(rows[1]['missing_reference_documents'],[{'url':'b','title':'B','source':None,'published_at':None}])
        self.assertIsNone(rows[2]['missing_reference_documents'])
        self.assertEqual(coverage_summary(rows)['abstention']['questions'],3)

    def test_metadata_counts_toward_capacity_and_oversize_evidence_is_rejected(self):
        from types import SimpleNamespace
        cfg=SimpleNamespace(require_role=lambda _:None,online_context_tokens=200000,
            online_max_output_tokens=65536,online_capacity_source='synthetic')
        native='Original source text.'
        context=native+render_source_metadata(source_metadata_rows(self.objects()))
        body={'messages':[{'role':'system','content':context}],'max_completion_tokens':65536}
        cap=capacity_check(cfg,'final_answer',body,evidence=context)
        self.assertEqual(cap['evidence_proxy_tokens'],proxy_tokens(context))
        self.assertGreater(cap['evidence_proxy_tokens'],proxy_tokens(native))
        # Simulate a long metadata field without building a huge test document.
        with patch('temporal583_runtime.llm.proxy_tokens',side_effect=[30000,65537]):
            with self.assertRaises(StageError) as rejected:
                capacity_check(cfg,'final_answer',body,evidence=context)
        self.assertEqual(rejected.exception.status,'CAPACITY_ERROR')


class V3LiteralTests(unittest.TestCase):
    def test_whitespace_only_match_is_supplement_not_primary(self):
        helper=protocol_module('reassessment_retrieval')
        url='synthetic://literal';body='Alpha beta. Alpha\nbeta.'
        start=body.index('Alpha\n')
        obj={'kind':'chunk','raw_text':body[start:],'text':'Source cell\n'+body[start:],
            'source':{'url':url,'corpus_index':0,'char_start':start,'char_end':len(body)}}
        result=helper._literal([obj],[{'url':url,'fact':'Alpha beta.'}],
            {url:{'body':body,'corpus_index':0}},{0:url})
        self.assertEqual(result['literal_fact_recall'],0)
        self.assertEqual(result['literal_fact_recall_whitespace_normalized'],1)


if __name__=='__main__':unittest.main()
