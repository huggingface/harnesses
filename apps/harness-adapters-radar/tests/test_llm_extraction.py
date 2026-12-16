import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from llm_extraction import ReadmeExtractor, ExtractionError, validate_claim, number_in_text, chunks

CARD = '| Metric | Base | Adapter |\n| Tool calls per solved task | 10 | 11 |\n'


def raw(**changes):
    return dict(kind='tool_calls',benchmark='Terminal-Bench 2.1',metric='Tool calls per solved task',
                context='Same paired solved tasks',comparator='Base',statistic='mean',value_text='11',
                base_value_text='10',unit='calls',comparison_order='none',evidence=CARD,header_evidence=None,**changes)


def response(claims, finish='stop'):
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason=finish,message=SimpleNamespace(content=json.dumps({'claims':claims})))],
                           usage=SimpleNamespace(prompt_tokens=100,completion_tokens=200))


class LLMExtractionTests(unittest.TestCase):
    def validate(self, claim, card=CARD):
        return validate_claim(claim,card,0,'org/model','sha','model','deepinfra')

    def test_baseline_table_row_is_not_adapter_result(self):
        text='| `Base Qwen3.5-9B` | Base | 33.12% |'
        candidate=raw();candidate.update(kind='benchmark',unit='%',metric='accuracy',
            value_text='33.12%',base_value_text=None,evidence=text)
        with self.assertRaisesRegex(ValueError,'baseline row'):
            self.validate(candidate,text)

    def test_paired_values_are_grounded_and_normalized(self):
        claim=self.validate(raw())
        self.assertAlmostEqual(claim['relative_value'],110)
        self.assertEqual(claim['method'],'inference-providers')
        self.assertIn('/sha/README.md#L1',claim['source'])
        self.assertEqual(claim['extraction_provider'],'deepinfra')

    def test_invented_evidence_and_values_are_rejected(self):
        for change in [{'evidence':'model scored 99%'},{'base_value_text':'3'},{'unit':'tokens'},{'value_text':'99'}]:
            candidate=raw();candidate.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.validate(candidate)

    def test_explicit_k_suffix_is_scaled_locally(self):
        text='| Output tokens | Base 10k | Adapter 11.7k |'
        candidate=raw();candidate.update(kind='output_tokens',metric='Output tokens',unit='tokens',evidence=text,
            value_text='11.7k',base_value_text='10k')
        claim=self.validate(candidate,text)
        self.assertEqual(claim['value'],11700)
        self.assertEqual(claim['base_value'],10000)
        self.assertEqual(claim['relative_value'],117)
        self.assertEqual(claim['reported_value_text'],'11.7k')

    def test_explicit_percentage_unit_and_scale_are_normalized(self):
        text='pass@3 = 70.8%'
        candidate=raw();candidate.update(kind='benchmark',metric='pass@3',unit='score',evidence=text,
            value_text='70.8%',base_value_text=None)
        claim=self.validate(candidate,text)
        self.assertEqual(claim['unit'],'%')
        self.assertEqual(claim['value'],70.8)

    def test_pass_caret_cannot_be_invented_from_pass_at_evidence(self):
        text='pass@3 = 70.8%'
        candidate=raw();candidate.update(kind='benchmark',metric='pass^3',unit='%',evidence=text,
            value_text='70.8%',base_value_text=None)
        with self.assertRaises(ValueError): self.validate(candidate,text)

    def test_declared_arrow_order_yields_paired_counts_without_llm_arithmetic(self):
        text='Tool calls: base → adapter, 87.6 → 70.1 (0.77×)'
        candidate=raw();candidate.update(evidence=text,value_text='87.6 → 70.1 (0.77×)',base_value_text=None,comparison_order='base_to_model')
        claim=self.validate(candidate,text)
        self.assertEqual(claim['value'],70.1)
        self.assertEqual(claim['base_value'],87.6)
        self.assertAlmostEqual(claim['relative_value'],70.1/87.6*100)

    def test_whitespace_normalized_quotes_recover_original_readme_text(self):
        text='Tool calls per task: base 10,\n  adapter 11.'
        candidate=raw();candidate.update(evidence='Tool calls per task: base 10, adapter 11.')
        claim=self.validate(candidate,text)
        self.assertEqual(claim['evidence'],text)

    def test_partial_numeric_substrings_are_not_measurements(self):
        candidate=raw();candidate.update(evidence='Tool calls: 110 against base 100',value_text='11',base_value_text='10')
        with self.assertRaises(ValueError): self.validate(candidate,candidate['evidence'])

    def test_explicit_reported_base_ratio_is_normalized(self):
        text='Means per task, base model → adapter.\n| Tool calls | 87.6 → 70.1 (0.77×) |'
        candidate=raw();candidate.update(evidence='| Tool calls | 87.6 → 70.1 (0.77×) |',value_text='0.77×',base_value_text=None,unit='%',metric='Tool calls reduction')
        claim=self.validate(candidate,text)
        self.assertEqual(claim['unit'],'ratio')
        self.assertEqual(claim['relative_value'],77)
        self.assertIsNone(claim['base_value'])
        after=self.validate(candidate,candidate['evidence']+'\nMeans per task, base model → adapter.')
        self.assertEqual(after['relative_value'],77)
        with self.assertRaises(ValueError):
            self.validate(candidate,candidate['evidence'])

    def test_explicit_tokens_per_second_literal_determines_speed_kind(self):
        candidate=raw();candidate.update(kind='output_tokens',metric='decode_speed',unit='tokens',evidence='Decode speed: 60.7 tok/s',value_text='60.7 tok/s',base_value_text=None)
        claim=self.validate(candidate,candidate['evidence'])
        self.assertEqual(claim['kind'],'tps')
        self.assertEqual(claim['unit'],'tok/s')
        self.assertEqual(claim['speed_phase'],'decode')

    def test_single_attempt_table_uses_the_stated_evaluation_protocol(self):
        text='## Results\nEvaluated with one attempt per task at temperature 0.8.\n| Tasks | Base | Adapter |\n| Held-out tasks | 69.3% | 84.7% |'
        candidate=raw();candidate.update(kind='benchmark',metric='pass@1',unit='%',evidence='| Held-out tasks | 69.3% | 84.7% |',header_evidence='| Tasks | Base | Adapter |',value_text='84.7%',base_value_text='69.3%')
        claim=self.validate(candidate,text)
        self.assertEqual(claim['value'],84.7)
        self.assertEqual(claim['metric_group'],'pass@1')
        self.assertIn('one attempt',claim['metric_basis'])

    def test_signed_percentage_change_is_not_a_negative_count(self):
        text='| Tool calls, on tasks both solved | −39% |'
        candidate=raw();candidate.update(metric='Tool calls reduction',unit='%',evidence=text,value_text='−39%',base_value_text=None)
        claim=self.validate(candidate,text)
        self.assertEqual(claim['value'],-39)
        self.assertEqual(claim['relative_value'],61)

    def test_original_markdown_is_recovered_without_paraphrasing(self):
        text='Tool calls per task: base **10**, adapter **11**.'
        candidate=raw();candidate.update(evidence='Tool calls per task: base 10, adapter 11.')
        claim=self.validate(candidate,text)
        self.assertIn('**10**',claim['evidence'])
        self.assertIn('**11**',claim['evidence'])
        candidate['evidence']='Tool calls per task: base 10, adapter 12.'
        with self.assertRaises(ValueError): self.validate(candidate,text)

    def test_later_chunk_failure_preserves_earlier_verified_values(self):
        def complete(**kwargs):
            part=json.loads(kwargs['messages'][1]['content'])['readme_excerpt']
            if CARD in part:return response([raw()])
            raise RuntimeError('provider unavailable')
        client=SimpleNamespace(chat_completion=Mock(side_effect=complete))
        with TemporaryDirectory() as directory:
            claims,metadata=ReadmeExtractor(cache_dir=directory,chunk_chars=2500,client=client).extract(CARD+'Extra content.\n'*500,{},'org/model','sha')
            self.assertEqual(len(claims),1)
            self.assertEqual(claims[0]['value'],11)
            self.assertTrue(metadata['chunk_errors'])

    def test_scaling_and_fractions(self):
        self.assertEqual(number_in_text('11.7k','tokens'),11700)
        self.assertAlmostEqual(number_in_text('85/96','%'),88.5416666667)
        self.assertEqual(number_in_text('0.8','score'),0.8)
        with self.assertRaises(ValueError): number_in_text('80%','score')
        with self.assertRaises(ValueError): number_in_text('3/0','%')

    def test_client_uses_schema_cache_and_model_configuration(self):
        client=SimpleNamespace(chat_completion=Mock(return_value=response([raw()])))
        with TemporaryDirectory() as directory:
            extractor=ReadmeExtractor(model='test-model',provider='deepinfra',cache_dir=directory,client=client)
            first,metadata=extractor.extract(CARD,{},'org/model','sha')
            second,cached=extractor.extract(CARD,{},'org/model','sha')
            self.assertEqual(first,second)
            self.assertFalse(metadata['cache_hit']);self.assertTrue(cached['cache_hit'])
            self.assertEqual(client.chat_completion.call_count,1)
            request=client.chat_completion.call_args.kwargs
            self.assertEqual(request['model'],'test-model')
            self.assertEqual(request['response_format']['type'],'json_schema')
            self.assertIn(CARD,json.loads(request['messages'][1]['content'])['readme_excerpt'])
            extractor.extract(CARD,{},'org/model','new-sha')
            self.assertEqual(client.chat_completion.call_count,2)

    def test_cached_raw_claims_are_revalidated_without_new_inference(self):
        client=SimpleNamespace(chat_completion=Mock(return_value=response([raw()])))
        with TemporaryDirectory() as directory:
            extractor=ReadmeExtractor(cache_dir=directory,client=client)
            extractor.extract(CARD,{},'org/model','sha')
            path=next(Path(directory).glob('*.json'))
            cached=json.loads(path.read_text());cached['claims'][0]['value']=999;path.write_text(json.dumps(cached))
            claims,metadata=extractor.extract(CARD,{},'org/model','sha')
            self.assertEqual(claims[0]['value'],11)
            self.assertTrue(metadata['cache_hit'])
            self.assertEqual(client.chat_completion.call_count,1)

    def test_bad_output_does_not_get_cached(self):
        client=SimpleNamespace(chat_completion=Mock(return_value=response([{'hallucinated':42}])))
        with TemporaryDirectory() as directory:
            extractor=ReadmeExtractor(cache_dir=directory,client=client)
            with self.assertRaises(ExtractionError): extractor.extract(CARD,{},'org/model','sha')
            self.assertEqual(list(Path(directory).glob('*.json')),[])

    def test_partial_validation_is_explicit(self):
        invalid=raw();invalid['value_text']='50'
        client=SimpleNamespace(chat_completion=Mock(return_value=response([raw(),invalid])))
        with TemporaryDirectory() as directory:
            claims,metadata=ReadmeExtractor(cache_dir=directory,client=client).extract(CARD,{},'org/model','sha')
        self.assertEqual(len(claims),1)
        self.assertEqual(len(metadata['rejected_claims']),1)

    def test_entire_card_is_chunked_and_overlap_deduplicated(self):
        text='Intro.\n'*400+CARD+'Tail.\n'*600
        segments=list(chunks(text,2500))
        covered=set()
        for start,part in segments: covered.update(range(start,start+len(part)))
        self.assertEqual(covered,set(range(len(text))))
        client=SimpleNamespace(chat_completion=Mock(side_effect=lambda **kw:response([raw()] if CARD in json.loads(kw['messages'][1]['content'])['readme_excerpt'] else [])))
        with TemporaryDirectory() as directory:
            result,_=ReadmeExtractor(cache_dir=directory,chunk_chars=2500,client=client).extract(text,{},'org/model','sha')
        self.assertEqual(len(result),1)
        self.assertGreater(client.chat_completion.call_count,1)

    def test_truncated_result_retries_smaller_chunks(self):
        client=SimpleNamespace(chat_completion=Mock(side_effect=[response([],finish='length'),response([]),response([]),response([])]))
        with TemporaryDirectory() as directory:
            result,_=ReadmeExtractor(cache_dir=directory,client=client).extract('a'*5000,{},'org/model','sha')
        self.assertEqual(result,[])
        self.assertGreater(client.chat_completion.call_count,1)


class SnapshotRefreshTests(unittest.TestCase):
    def test_failed_provider_refresh_preserves_previous_claims_and_records_failure(self):
        import contextlib
        import io
        import collect
        from unittest.mock import patch
        with TemporaryDirectory() as directory:
            root=Path(directory); snapshot=root/'snapshot.json'; output=root/'output.json'; card=root/'README.md'
            card.write_text(CARD)
            old={'kind':'tool_calls','benchmark':'Terminal-Bench 2.1','metric':'Tool calls','value':11,'unit':'calls','context':'paired','source':'https://huggingface.co/org/model','evidence':CARD,'method':'table'}
            snapshot.write_text(json.dumps({'adapters':[{'id':'org/model','url':'https://huggingface.co/org/model','revision':'sha','base_model':['org/base'],'claims':[old],'mentions':[],'discovered_by':['specified'],'status':'ok'}],'errors':[]}))
            with patch('llm_extraction.ReadmeExtractor') as factory, patch.object(collect,'HfApi'), patch.object(collect,'hf_hub_download',return_value=str(card)), patch('sys.argv',['collect.py','--snapshot',str(snapshot),'--output',str(output)]), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                factory.return_value.extract.side_effect=ExtractionError('Provider unavailable')
                result=collect.main()
            self.assertEqual(result,2)
            data=json.loads(output.read_text()); adapter=data['adapters'][0]
            self.assertEqual(adapter['claims'],[old])
            self.assertEqual(adapter['status'],'stale')
            self.assertEqual(adapter['extraction_attempt']['status'],'failed')
            self.assertEqual(data['errors'][0]['stage'],'extraction')
            self.assertEqual(data['extraction_run']['engine'],'llm')

if __name__=='__main__': unittest.main()
