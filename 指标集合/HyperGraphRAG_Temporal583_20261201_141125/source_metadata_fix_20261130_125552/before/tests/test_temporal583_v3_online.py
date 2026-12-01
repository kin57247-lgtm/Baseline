"""V3 online/freeze/scoring integration and exact-literal protocol regressions."""
import json
from pathlib import Path
import unittest
from unittest.mock import AsyncMock,patch

import test_temporal583_online as online_fixture
from temporal583_runtime.graph_bundle import read_json,save_json
from temporal583_runtime.online import generate
from temporal583_runtime.online_protocol import protocol_module
from temporal583_runtime.online_scoring import forbid_gold,freeze,score_and_report
from temporal583_runtime.v3_inputs import PROFILE
from temporal583_runtime.v3_online import RULES,PROTOCOL,OUT_NAME


class V3OnlineTests(unittest.IsolatedAsyncioTestCase):
    setUp=online_fixture.OnlineTests.setUp
    prepare=online_fixture.OnlineTests.prepare
    native_output=staticmethod(online_fixture.OnlineTests.native_output)
    ok=online_fixture.OnlineTests.ok
    ready=online_fixture.OnlineTests.ready
    transport=online_fixture.OnlineTests.transport

    async def test_v3_native_qa_freeze_and_shared_score_adapter(self):
        await self.ready()
        with forbid_gold(),patch('temporal583_runtime.online.asyncio.sleep',new=AsyncMock()):
            predictions=await generate(self.run,self.config,graph=self.graph,
                queries=self.queries,allow_subset=True,transport=self.transport(),
                corpus_profile=PROFILE,rules_file=RULES)
            self.assertEqual(predictions[0]['corpus_profile'],PROFILE)
            self.assertEqual(len(predictions[0]['request_reference']),2)
            out=freeze(self.run,predictions,self.queries,denominator=1,rules_file=RULES,output_name=OUT_NAME)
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
