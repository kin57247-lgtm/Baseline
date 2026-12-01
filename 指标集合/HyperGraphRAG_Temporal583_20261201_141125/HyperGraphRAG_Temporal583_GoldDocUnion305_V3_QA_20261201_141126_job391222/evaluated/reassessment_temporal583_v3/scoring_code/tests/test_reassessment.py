"""Protocol boundaries and a fully offline synthetic freeze/score integration."""
import copy
import csv
import hashlib
import json
from pathlib import Path
import socket
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from evaluate.reassessment_parser import question_protocol,parse_reply
from evaluate.reassessment_answers import score_frozen
from evaluate.reassessment_retrieval import ranked_metrics,evaluate_retrieval,_literal
from evaluate.reassessment_efficiency import _requests,quantiles
from evaluate.reassess_temporal583 import freeze,score,sha
from evaluate.reassessment_report import write_report
from scrpits import run_th_rag_temporal583_protocol as full_protocol

RULES=json.loads((REPO/'evaluate/reassessment_rules_v1.json').read_text())


class ParserTests(unittest.TestCase):
    def parse(self,text,query='Did the date change?',**kwargs):
        return parse_reply(text,question_protocol(query,RULES),RULES,**kwargs)

    def test_eight_protocol_examples(self):
        examples=[
            ('Did the date change?','**Yes — the date was moved.**','Yes'),
            ('Did the date change?','No, the date stayed the same.','No'),
            ('Did the date change?','No longer available.',None),
            ('Did the date change?','The article suggests yes.',None),
            ('Did the date change?','Yes; No',None),
            ('Were the reports consistent or changed?','Yes.',None),
            ('Did it ship? Did the price change?','Yes; No','Yes; No'),
            ('Did it ship? Did the price change?','Yes.',None),
        ]
        for q,text,want in examples:
            with self.subTest(text=text):
                got=self.parse(text,q)
                self.assertEqual(got['final_answer'],want)
                self.assertEqual(got['prediction_status'],'OK' if want else 'UNPARSED')

    def test_negation_does_not_flip_label(self):
        self.assertEqual(self.parse('No.','Was there no change?')['final_answer'],'No')

    def test_relative_wh_words_do_not_make_boolean_question_open(self):
        for query in ('Was there a change in what she learned?',
                      'After the report, which discussed events, did the date change?',
                      'Did the report change after the article which discussed it?'):
            self.assertEqual(question_protocol(query,RULES)['parts'][0]['kind'],'boolean')

    def test_ascii_hyphen_is_not_part_of_a_larger_word(self):
        self.assertEqual(self.parse('No-name company')['prediction_status'],'UNPARSED')
        self.assertEqual(self.parse('Yes - the date changed.')['final_answer'],'Yes')

    def test_prefix_requires_complete_label_and_punctuation(self):
        for text in ('Yes indeed','Nobody knows','No longer available.','Yesfoo','No change was found'):
            with self.subTest(text=text):self.assertEqual(self.parse(text)['prediction_status'],'UNPARSED')

    def test_registered_dashes_and_markdown(self):
        for text in ('Yes—changed.','Yes – changed.','**Yes** — changed.','__Yes__, changed.','`Yes`: changed.'):
            with self.subTest(text=text):self.assertEqual(self.parse(text)['final_answer'],'Yes')

    def test_single_paired_fence(self):
        self.assertEqual(self.parse('```text\nYes\n```')['final_answer'],'Yes')
        self.assertEqual(self.parse('```\nYes\nNo\n```')['prediction_status'],'UNPARSED')

    def test_unpaired_shell_rejected(self):
        for text in ('**Yes','```Yes'):
            self.assertEqual(self.parse(text)['prediction_status'],'UNPARSED')

    def test_json_answer_and_optional_explanation(self):
        got=self.parse('{"final_answer":"Yes","explanation":"Synthetic rationale"}')
        self.assertEqual(got['final_answer'],'Yes');self.assertIsNotNone(got['explanation'])
        self.assertEqual(self.parse('{"short_answer":"No"}')['final_answer'],'No')

    def test_duplicate_and_multiple_fields_rejected(self):
        for text in ('{"final_answer":"Yes","final_answer":"No"}',
                     '{"final_answer":"Yes","short_answer":"Yes"}',
                     '{"explanation":"Yes"}'):
            self.assertEqual(self.parse(text)['prediction_status'],'UNPARSED')

    def test_unique_final_marker(self):
        self.assertEqual(self.parse('Final answer: Yes\nReasoning is separate.')['final_answer'],'Yes')
        self.assertEqual(self.parse('Final answer: Yes\nFinal answer: No')['prediction_status'],'UNPARSED')

    def test_marked_overall_answer_conflicts_with_numbered_subanswer(self):
        self.assertEqual(self.parse('Final answer: Yes\nSubanswer 1: No')['prediction_status'],'UNPARSED')

    def test_final_marker_cannot_override_contradictory_head_label(self):
        self.assertEqual(self.parse('Yes\nFinal answer: No')['prediction_status'],'UNPARSED')
        self.assertEqual(self.parse('Reasoning mentions No.\nFinal answer: Yes')['final_answer'],'Yes')
        self.assertEqual(self.parse('Yes\nFinal answer: Yes')['final_answer'],'Yes')

    def test_conflicting_independent_labels_rejected(self):
        for text in ('Yes. No.','Yes\nNo','Yes or No'):
            self.assertEqual(self.parse(text)['prediction_status'],'UNPARSED')

    def test_labels_in_reasoning_not_searched(self):
        self.assertEqual(self.parse('The article suggests yes.')['prediction_status'],'UNPARSED')
        self.assertEqual(self.parse('Yes, the competing view said No.')['final_answer'],'Yes')

    def test_compound_complete_and_conflicting_fields(self):
        q='Did it ship? Did the price change?'
        self.assertEqual(self.parse('Yes; No',q)['final_answer'],'Yes; No')
        text='{"final_answer":"Yes; No","subanswers":["No","Yes"]}'
        self.assertEqual(self.parse(text,q)['prediction_status'],'UNPARSED')
        self.assertEqual(self.parse('Yes; No; Yes',q)['prediction_status'],'UNPARSED')

    def test_choice_continuation_not_independent_question(self):
        p=question_protocol('Which source covered the launch? Alpha or Beta?',RULES)
        self.assertEqual(len(p['parts']),1)
        self.assertEqual(p['parts'][0]['allowed_labels'][:2],['Alpha','Beta'])

    def test_conjunction_one_overall_judgment(self):
        self.assertEqual(len(question_protocol('Did it ship and did the price change?',RULES)['parts']),1)

    def test_abstention_is_not_no(self):
        for text in ('Insufficient evidence.','Cannot determine from the provided evidence.','Cannot determine—no source was provided.'):
            p=self.parse(text);self.assertEqual(p['final_answer'],'Insufficient evidence');self.assertTrue(p['abstention'])

    def test_no_synonym_mapping(self):
        self.assertEqual(self.parse('Consistent.')['prediction_status'],'UNPARSED')
        self.assertEqual(self.parse('Yes.','Were reports consistent/inconsistent?')['prediction_status'],'UNPARSED')

    def test_open_short_answer_not_cut(self):
        self.assertEqual(self.parse('Aster Observatory','Which observatory opened?')['final_answer'],'Aster Observatory')
        self.assertEqual(self.parse(' '.join(['word']*13),'Which observatory opened?')['prediction_status'],'UNPARSED')
        self.assertEqual(self.parse('According to the evidence, Aster.','Which observatory opened?')['prediction_status'],'UNPARSED')

    def test_abnormal_end_and_transport_states(self):
        for finish in ('length','repeat','max_tokens'):
            self.assertEqual(self.parse('Yes',finish_reason=finish)['prediction_status'],'TRUNCATED')
        self.assertEqual(self.parse('Yes',status='DISPATCH_UNKNOWN')['prediction_status'],'DISPATCH_UNKNOWN')
        self.assertEqual(self.parse('',finish_reason='stop')['prediction_status'],'EMPTY')

    def test_raw_pass_separate_from_recovery(self):
        self.assertTrue(self.parse('Yes.')['raw_format_pass'])
        self.assertTrue(self.parse('Yes, changed.')['recovered_format'])


class MetricTests(unittest.TestCase):
    def test_fixed_denominator_failures_and_macro_f1(self):
        ps=[{'question_id':0,'query':'Did it ship?','prediction_status':'OK','final_answer':'Yes',
             'original_prediction_status':'OK','original_scoring_string':'Yes, it shipped.','recovered_format':True},
            {'question_id':1,'query':'Did it ship?','prediction_status':'UNPARSED','final_answer':None,
             'original_prediction_status':'UNPARSED','original_scoring_string':None}]
        gs=[{'question_id':0,'query':'Did it ship?','answer':'Yes'},{'question_id':1,'query':'Did it ship?','answer':'No'}]
        protocols={i:question_protocol('Did it ship?',RULES) for i in (0,1)}
        scores,rows=score_frozen(ps,gs,protocols,REPO/'evaluate/judge_F1.py',2)
        self.assertEqual(scores['main']['exact_match'],.5)
        self.assertEqual(scores['main']['contains_gold_accuracy'],.5)
        self.assertEqual(scores['counts']['unparsed'],1)
        self.assertIn('UNPARSED',scores['macro_class_f1_diagnostic']['confusion_matrix']['no'])

    def test_ranked_precision_empty_slots(self):
        m=ranked_metrics(['a'],{'a','b'},5)
        self.assertEqual(m['P'],.2);self.assertEqual(m['R'],.5);self.assertEqual(m['AllDoc'],0)

    def test_ndcg_perfect_and_missing(self):
        self.assertEqual(ranked_metrics(['a','b'],{'a','b'},5)['nDCG'],1)
        self.assertEqual(ranked_metrics([],{'a'},5)['nDCG'],0)

    def test_native_unknown_not_fabricated(self):
        doc={'url':'synthetic://a','corpus_index':0,'body':'A fact.'}
        g=[{'question_id':0,'evidence_list':[{'url':doc['url'],'fact':'A fact.'}]}]
        p=[{'question_id':0,'evidence_delivery_state':'NOT_DISPATCHED','native_candidates':None}]
        r=evaluate_retrieval(p,g,[doc])
        self.assertEqual(r['metrics']['Native_P@5']['value'],'NA')
        self.assertEqual(r['metrics']['Delivered_P@5']['value'],0)
        self.assertEqual(r['metrics']['Delivered_P@5']['valid_denominator'],1)
        self.assertEqual(r['fixed_583_cohort_coverage']['Delivered_P@5']['fraction_of_fixed_583'],1)

    def test_uncertain_delivery_na(self):
        g=[{'question_id':0,'evidence_list':[{'url':'synthetic://a','fact':'A fact.'}]}]
        p=[{'question_id':0,'evidence_delivery_state':'DISPATCH_UNCERTAIN_OR_FAILED'}]
        r=evaluate_retrieval(p,g,[{'url':'synthetic://a','corpus_index':0,'body':'A fact.'}])
        self.assertEqual(r['metrics']['Delivered_P@5']['value'],'NA')

    def literal(self,body,intervals,*,derived=False):
        url='synthetic://a';doc={'url':url,'corpus_index':0,'body':body}
        objs=[{'kind':'chunk','text':f'[Chunk {i}]\n'+body[a:b],
               'source':{'url':url,'corpus_index':0,'char_start':a,'char_end':b},'derived_summary':derived}
              for i,(a,b) in enumerate(intervals)]
        return _literal(objs,[{'url':url,'fact':body}],{url:doc},{0:url})

    def test_adjacent_raw_spans_merge(self):
        self.assertEqual(self.literal('Alpha starts.',[(0,6),(6,13)])['AllLiteralFact_delivered'],1)

    def test_v3_primary_literal_match_is_exact_and_whitespace_is_supplementary(self):
        body='Alpha\nstarts.';url='synthetic://a'
        doc={'url':url,'corpus_index':0,'body':body}
        obj={'kind':'chunk','text':'[Chunk 1]\n'+body,
             'source':{'url':url,'corpus_index':0,'char_start':0,'char_end':len(body)}}
        result=_literal([obj],[{'url':url,'fact':'Alpha starts.'}],{url:doc},{0:url})
        self.assertEqual(result['literal_fact_recall'],'NA')
        self.assertEqual(result['literal_fact_recall_whitespace_normalized'],1)

    def test_uninjected_gap_never_bridged(self):
        body='Alpha MISSING Omega.'
        self.assertEqual(self.literal(body,[(0,6),(body.index('Omega'),len(body))])['AllLiteralFact_delivered'],0)

    def test_derived_summary_is_not_raw_fact(self):
        self.assertEqual(self.literal('Alpha starts.',[(0,13)],derived=True)['literal_fact_recall'],0)

    def test_cache_dedup_and_reasoning_subitem(self):
        ev={'request_hash':'one','dispatch_count':1,'status':'OK','usage':{'prompt_tokens':10,'completion_tokens':5,'completion_tokens_details':{'reasoning_tokens':2}},'latency_seconds':2,'cache_reuse':False}
        r=_requests([ev,dict(ev),dict(ev,cache_reuse=True)])
        self.assertEqual(r['actual_sends'],1);self.assertEqual(r['logical_request_positions'],3)
        self.assertEqual(r['successful_cache_reuse_positions'],1)
        self.assertEqual(r['provider_tokens']['completion_tokens']['observed_sum'],5)
        self.assertEqual(r['provider_tokens']['reasoning_tokens']['observed_sum'],2)
        self.assertEqual(r['cost']['value'],'NA')

    def test_quantile_definition(self):
        self.assertEqual(quantiles([0,10])['P50'],5);self.assertEqual(quantiles([0,10])['P95'],9.5)


class FreezeIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.run=self.root/'run';self.workspace=self.root/'workspace';self.out=self.root/'reassessment'
        for p in [self.run/'generated',self.run/'evaluated',self.run/'runtime/temporal583/requests',
                  self.workspace/'datasets/temporal583/online',self.workspace/'datasets/temporal583/evaluation',
                  self.workspace/'datasets/temporal583/build',self.workspace/'datasets/temporal583/raw']:
            p.mkdir(parents=True)
        self.rules=copy.deepcopy(RULES);self.rules['denominator']=2
        self.rulepath=self.root/'rules.json';self.rulepath.write_text(json.dumps(self.rules))
        self.queries=[{'question_id':0,'query':'Did the observatory open?'},{'question_id':2,'query':'Did it close?'}]
        self.gold=[dict(q,answer='Yes' if q['question_id']==0 else 'No',question_type='temporal_query',evidence_list=[{'url':'synthetic://a','fact':'It opened.'}]) for q in self.queries]
        full=[{k:v for k,v in self.gold[0].items() if k!='question_id'}, {'question_type':'other','query':'Other?'}, {k:v for k,v in self.gold[1].items() if k!='question_id'}]
        self.goldpath=self.workspace/'datasets/temporal583/evaluation/gold.jsonl'
        self.write_jsonl(self.workspace/'datasets/temporal583/online/queries.jsonl',self.queries)
        self.write_jsonl(self.goldpath,self.gold)
        (self.workspace/'datasets/temporal583/raw/MultiHopRAG.json').write_text(json.dumps(full))
        doc={'url':'synthetic://a','corpus_index':0,'body':'It opened.','body_sha256':hashlib.sha256(b'It opened.').hexdigest()}
        self.write_jsonl(self.workspace/'datasets/temporal583/build/documents.jsonl',[doc])
        obj={'kind':'chunk','object_id':'c','text':'[Chunk 1]\nIt opened.', 'source':{'url':doc['url'],'corpus_index':0,'char_start':0,'char_end':10}}
        predictions=[]
        for q in self.queries:
            qid=q['question_id'];text='Yes—It opened.' if qid==0 else None;status='OK' if qid==0 else 'PROVIDER_ERROR'
            path=self.run/f'runtime/temporal583/requests/{qid}.json'
            path.write_text(json.dumps({'request_hash':f'q{qid}','object_id':qid,'stage':'final_answer','status':status,
                'finish_reason':'stop' if qid==0 else None,'content':text,'dispatch_count':1,
                'response':{'choices':[{'message':{'content':text}}]},
                'request':{'messages':[{'role':'user','content':obj['text']}]}}))
            predictions.append({**q,'method':'TH_RAG','run_id':'synthetic','corpus_profile':'synthetic',
                'prediction_status':status,'final_answer':text,'result':text,
                'requests':[{'reference':str(path),'request_hash':f'q{qid}','stage':'final_answer','status':status,'dispatch_count':1,'cache_reuse':False}],
                'ordered_delivered_evidence':[obj] if qid==0 else [],
                'evidence_delivery_state':'ACCEPTED' if qid==0 else 'NOT_DISPATCHED'})
        self.predpath=self.run/'generated/temporal583_answers_short.json';self.predpath.write_text(json.dumps(predictions))
        self.scorepath=self.run/'evaluated/temporal583_eval_f1.json';self.scorepath.write_text('{"total":2,"main_denominator":2,"compared":1}')

    def write_jsonl(self,path,rows):path.write_text('\n'.join(json.dumps(r) for r in rows)+'\n')

    def freeze(self):return freeze(self.run,self.out,self.workspace,self.rulepath,progress=None)

    def make_plain_answers(self,question_ids):
        predictions=json.loads(self.predpath.read_text())
        for p in predictions:
            if p['question_id'] not in question_ids:continue
            answer='Yes' if p['question_id']==0 else 'No'
            p.update(prediction_status='OK',final_answer=answer,result=answer)
            p['requests'][0]['status']='OK'
            rawpath=Path(p['requests'][0]['reference']);raw=json.loads(rawpath.read_text())
            raw.update(status='OK',content=answer,finish_reason='stop')
            raw['response']['choices'][0]['message']['content']=answer
            rawpath.write_text(json.dumps(raw))
        self.predpath.write_text(json.dumps(predictions))

    def test_review_joins_by_id_when_gold_is_reordered(self):
        self.make_plain_answers({0})
        self.write_jsonl(self.goldpath,list(reversed(self.gold)))
        self.freeze();score(self.out,progress=None)
        with (self.out/'review_cases.csv').open(encoding='utf-8-sig',newline='') as stream:
            rows=list(csv.DictReader(stream))
        self.assertEqual([int(r['question_id']) for r in rows],[2])
        self.assertEqual(rows[0]['prediction_status'],'PROVIDER_ERROR')

    def test_empty_review_still_has_a_header_and_output_hash(self):
        self.make_plain_answers({0,2})
        self.freeze();manifest,result=score(self.out,progress=None)
        self.assertEqual(result['main']['exact_match'],1)
        with (self.out/'review_cases.csv').open(encoding='utf-8-sig',newline='') as stream:
            reader=csv.DictReader(stream)
            self.assertIn('question_id',reader.fieldnames)
            self.assertEqual(list(reader),[])
        self.assertIn('review_cases.csv',manifest['outputs'])

    def test_new_run_freezes_before_native_score_and_builds_full_report(self):
        self.scorepath.unlink()
        manifest=freeze(self.run,self.out,self.workspace,self.rulepath,
                        defer_native_score=True,progress=None)
        self.assertTrue(manifest['deferred_native_scoring'])
        self.assertFalse(manifest['gold_opened'])
        self.assertNotIn('results_raw.json',manifest['files'])
        frozen_hash=sha(self.out/'predictions_frozen.jsonl')
        with self.assertRaisesRegex(ValueError,'Run native evaluation after freeze'):
            score(self.out,progress=None)
        self.scorepath.write_text('{"total":2,"exact_match":0,"f1_score":0}')
        done,result=score(self.out,progress=None)
        self.assertEqual(sha(self.out/'predictions_frozen.jsonl'),frozen_hash)
        self.assertEqual((self.out/'results_raw.json').read_bytes(),self.scorepath.read_bytes())
        self.assertTrue(done['deferred_native_score']['created_after_answer_freeze'])
        report=write_report(self.run,self.out)
        self.assertEqual(report['answer_scores']['main']['exact_match'],.5)
        conditional=report['retrieval_and_literal_evidence']['conditional_metrics']
        self.assertEqual(conditional['temporal_consistency_constraint_accuracy']['value'],'NA')
        self.assertTrue(conditional['temporal_consistency_constraint_accuracy']['reason'])
        self.assertIn('shared_build_observed_history',report['capacity_and_efficiency'])
        self.assertEqual(report['additional_protocol_accounting']['mutually_exclusive_pipeline_statuses']['TRUNCATED']['count'],0)
        for name in ('protocol_report.md','protocol_report.json','protocol_metrics.csv','protocol_report_manifest.json'):
            self.assertTrue((self.out/name).is_file(),name)

    def test_deferred_native_cannot_start_from_already_scored_run(self):
        with self.assertRaisesRegex(ValueError,'fresh run'):
            freeze(self.run,self.out,self.workspace,self.rulepath,
                   defer_native_score=True,progress=None)

    def driver_fixture(self):
        self.predpath.unlink();self.scorepath.unlink()
        shared=self.root/'shared';shared.mkdir()
        manifest=shared/'shared_graph_manifest.json';manifest.write_text('{}')
        (self.run/'shared_graph_manifest_at_submission.json').write_bytes(manifest.read_bytes())
        config=SimpleNamespace(results_dir=self.run,run_id='synthetic',
            get_answer_file=lambda:self.predpath,
            get_pipeline_state_file=lambda:self.run/'state.json')
        return shared,manifest,config

    def test_full_driver_orders_fresh_answers_freeze_native_score_and_report(self):
        shared,manifest,config=self.driver_fixture();calls=[]
        fake_config=SimpleNamespace(get_config=lambda name:config)
        def pipeline(dataset,steps):
            calls.extend(steps)
            if steps==['evaluation_f1']:
                self.assertEqual(calls,['import_shared','answer_generation_short','freeze','evaluation_f1'])
                with self.assertRaisesRegex(RuntimeError,'Offline evaluation'):
                    socket.create_connection(('127.0.0.1',9))
        modules={'config':fake_config,'pipeline':SimpleNamespace(run_pipeline=pipeline),
                 'scrpits.recover_th_rag_temporal583':SimpleNamespace(
                    import_shared=lambda cfg,allow_incomplete:calls.append('import_shared'))}
        with patch.dict('sys.modules',modules), \
             patch.dict('os.environ',{'SLURM_JOB_ID':'synthetic','TH_RAG_REUSE_SHARED_GRAPH':'1'}), \
             patch.object(full_protocol,'SHARED',shared), \
             patch.object(full_protocol,'preflight_inputs',return_value={'shared_manifest_sha256':sha(manifest)}), \
             patch('evaluate.reassess_temporal583.freeze',side_effect=lambda *a,**kw:calls.append('freeze')) as freezing, \
             patch('evaluate.reassess_temporal583.score',side_effect=lambda *a,**kw:calls.append('score')), \
             patch('evaluate.reassessment_report.write_report',side_effect=lambda *a,**kw:calls.append('report')):
            full_protocol.execute()
        self.assertEqual(calls,['import_shared','answer_generation_short','freeze','evaluation_f1','score','report'])
        self.assertTrue(freezing.call_args.kwargs['defer_native_score'])
        status=json.loads((self.run/'experiment_status.json').read_text())
        self.assertEqual(status['status'],'COMPLETE')
        self.assertEqual(status['evaluation_model_api_calls'],0)

    def test_full_driver_stops_before_scoring_after_generation_error(self):
        shared,manifest,config=self.driver_fixture()
        modules={'config':SimpleNamespace(get_config=lambda name:config),
                 'pipeline':SimpleNamespace(run_pipeline=lambda *a:(_ for _ in ()).throw(RuntimeError('generation failed'))),
                 'scrpits.recover_th_rag_temporal583':SimpleNamespace(import_shared=lambda *a,**kw:None)}
        with patch.dict('sys.modules',modules), \
             patch.dict('os.environ',{'SLURM_JOB_ID':'synthetic','TH_RAG_REUSE_SHARED_GRAPH':'1'}), \
             patch.object(full_protocol,'SHARED',shared), \
             patch.object(full_protocol,'preflight_inputs',return_value={'shared_manifest_sha256':sha(manifest)}), \
             patch('evaluate.reassess_temporal583.freeze') as freezing:
            with self.assertRaisesRegex(RuntimeError,'generation failed'):
                full_protocol.execute()
            freezing.assert_not_called()
        status=json.loads((self.run/'experiment_status.json').read_text())
        self.assertEqual(status['status'],'FAILED')

    def test_gold_not_read_until_predictions_are_frozen(self):
        original=Path.read_text;gold=self.goldpath;official=self.workspace/'datasets/temporal583/raw/MultiHopRAG.json'
        def guarded(path,*a,**kw):
            if path in {gold,official}:raise AssertionError('Gold was opened before freeze')
            return original(path,*a,**kw)
        with patch.object(Path,'read_text',guarded):self.freeze()
        self.assertTrue((self.out/'freeze_manifest.json').is_file())

    def test_offline_end_to_end_and_originals_unchanged(self):
        original={p:sha(p) for p in (self.predpath,self.scorepath)}
        with patch('socket.socket.connect',side_effect=AssertionError('No network')):
            self.freeze();manifest,result=score(self.out,progress=None)
        self.assertEqual(result['main']['exact_match'],.5)
        self.assertEqual(result['counts']['recovered'],1)
        self.assertEqual(result['answer_call_failure_rate'],.5)
        self.assertEqual(manifest['model_api_calls'],0)
        self.assertEqual(manifest['question_count'],2)
        for p,digest in original.items():self.assertEqual(sha(p),digest)
        for name in ('predictions_frozen.jsonl','scores_583.json','per_question_scores.csv','retrieval_delivery_metrics.json','results_raw.json','review_cases.csv'):
            self.assertTrue((self.out/name).is_file(),name)

    def test_frozen_mutation_rejected_before_gold(self):
        self.freeze();(self.out/'predictions_frozen.jsonl').write_text('tampered')
        with self.assertRaisesRegex(ValueError,'Frozen artifact changed'):score(self.out,progress=None)

    def test_existing_output_not_overwritten(self):
        self.freeze()
        with self.assertRaises(FileExistsError):self.freeze()

    def test_query_mismatch_rejected(self):
        rows=json.loads(self.predpath.read_text());rows[0]['query']='Different question';self.predpath.write_text(json.dumps(rows))
        with self.assertRaisesRegex(ValueError,'query mismatch'):self.freeze()

    def test_raw_file_missing_keeps_row(self):
        (self.run/'runtime/temporal583/requests/0.json').unlink();self.freeze()
        rows=[json.loads(x) for x in (self.out/'predictions_frozen.jsonl').read_text().splitlines()]
        self.assertEqual(len(rows),2);self.assertEqual(rows[0]['prediction_status'],'MISSING_RECORD')


if __name__=='__main__':unittest.main()
