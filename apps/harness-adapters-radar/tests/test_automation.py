import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

from dataset_store import measurement_rows,publish_snapshot
from llm_extraction import DEFAULT_MODEL,DEFAULT_PROVIDER,PROMPT_VERSION
from radar_jobs import reusable,refresh_one
from tag_adapters import add_tag,frontmatter,confirm_adapter,is_candidate,propose
from schedule_jobs import install,check_grants

def info(tags=None,**meta):
    m={'base_model':'base/model','base_model_relation':'adapter',**meta}
    return SimpleNamespace(id='org/model-pi-adapter',sha='a'*40,tags=tags or [],card_data=SimpleNamespace(to_dict=lambda:m),downloads=12,likes=1,last_modified=None)

class TagEditingTests(unittest.TestCase):
    def test_preserves_other_frontmatter_and_body(self):
        for card in ['---\nlicense: apache-2.0\n# keep\ntags:\n- peft\n- pi\nlanguage:\n- en\n---\n# model\nbody\n',
                     '---\nlicense: mit\ntags: [peft, pi]\nbase_model: base/model\n---\nbody',
                     '---\nlicense: mit\n---\nbody', '# model\nbody']:
            with self.subTest(card=card):
                result=add_tag(card);before,b=frontmatter(card);after,a=frontmatter(result)
                self.assertEqual(after,{**before,'tags':[*before.get('tags',[]),'harness-adapter']})
                self.assertEqual(result[a.end():],card[b.end():] if b else card)
                self.assertEqual(add_tag(result),result)

    def test_crlf_and_existing_tag(self):
        card='---\r\ntags: [pi]\r\nlicense: mit\r\n---\r\nbody\r\n'
        self.assertIn('\r\n- harness-adapter\r\n',add_tag(card))
        existing='---\ntags: [harness-adapter]\n---\nbody'
        self.assertEqual(add_tag(existing),existing)

    def test_ambiguous_metadata_is_not_rewritten(self):
        for card in ['---\ntags: peft\n---\nbody','---\ntags: &x [peft]\nother: *x\n---\nbody','---\ntags: [peft]\ntags: [pi]\n---\nbody']:
            with self.subTest(card=card),self.assertRaises(ValueError):add_tag(card)

    def test_name_and_usage_alone_do_not_confirm(self):
        self.assertTrue(is_candidate(info(),set()))
        for card in ['Use this LoRA adapter in pi-coding-agent.','This LoRA adapter was trained on math, and can be served in OpenCode.','This is not a harness adapter.','```\nThis is a harness adapter.\n```']:
            self.assertIsNone(confirm_adapter(info(),card,set()))
        self.assertIsNotNone(confirm_adapter(info(),'This is a harness adapter trained for the pi harness.',set()))

    def test_declared_descendant_and_tagged_model(self):
        self.assertEqual(confirm_adapter(info(),'model',{'base/model'})['reason'],'declared-parent')
        self.assertFalse(is_candidate(info(['harness-adapter']),set()))
        self.assertIsNone(confirm_adapter(info(),'---\ntags: [harness-adapter]\n---\nThis is a harness adapter.',set()))

    def test_closed_pr_prevents_reopening(self):
        api=Mock();api.get_repo_discussions.return_value=[SimpleNamespace(title='Add harness-adapter tag',status='closed',num=12)]
        result=propose(api,info(),'body',{'reason':'test','evidence':'model','harnesses':['pi']})
        self.assertEqual(result['status'],'closed');api.create_commit.assert_not_called()

    def test_dry_run_and_optimistic_base_sha(self):
        api=Mock();api.get_repo_discussions.return_value=[]
        evidence={'reason':'explicit-readme','evidence':'This is a harness adapter.','harnesses':['pi']}
        self.assertEqual(propose(api,info(),'body',evidence,dry_run=True)['status'],'would-open');api.create_commit.assert_not_called()
        api.create_commit.return_value=SimpleNamespace(pr_url='https://huggingface.co/org/model/discussions/1')
        self.assertEqual(propose(api,info(),'body',evidence)['status'],'opened')
        kw=api.create_commit.call_args.kwargs
        self.assertTrue(kw['create_pr']);self.assertEqual(kw['parent_commit'],'a'*40)
        self.assertIn('## Evidence',kw['commit_description'])

class RefreshTests(unittest.TestCase):
    def old(self,text='card'):
        return {'id':'org/model-pi-adapter','status':'ok','claims':[{'value':0,'source':'pinned-old'}],
                'extraction':{'engine':'inference-providers','prompt_version':PROMPT_VERSION,'model':DEFAULT_MODEL,'provider':DEFAULT_PROVIDER,'readme_sha256':hashlib.sha256(text.encode()).hexdigest()}}

    def test_unchanged_readme_reuses_zero_score_without_inference(self):
        with TemporaryDirectory() as d:
            path=Path(d)/'README.md';path.write_text('card');old=self.old();extractor=Mock()
            with patch('radar_jobs.hf_hub_download',return_value=str(path)):
                a,result=refresh_one(Mock(),info(),old,extractor)
            self.assertEqual(result,'reused');self.assertEqual(a['claims'],old['claims']);extractor.extract.assert_not_called()

    def test_failed_refresh_preserves_values_and_marks_stale(self):
        with TemporaryDirectory() as d:
            path=Path(d)/'README.md';path.write_text('new card');old=self.old();extractor=Mock();extractor.extract.side_effect=RuntimeError('sensitive provider details')
            with patch('radar_jobs.hf_hub_download',return_value=str(path)):
                a,result=refresh_one(Mock(),info(),old,extractor)
            self.assertEqual(result,'failed');self.assertEqual(a['claims'],old['claims']);self.assertEqual(a['status'],'stale')
            self.assertEqual(a['extraction_attempt']['error'],'RuntimeError');self.assertNotIn('sensitive',json.dumps(a))

    def test_incomplete_chunk_cache_not_reused(self):
        old=self.old();old['extraction']['chunk_errors']=['truncated'];self.assertFalse(reusable(old,old['extraction']['readme_sha256']))

class DatasetTests(unittest.TestCase):
    def test_atomic_snapshot_tables_and_pinned_provenance(self):
        a={'id':'org/a','url':'https://huggingface.co/org/a','tags':['harness-adapter'],'claims':[{'kind':'benchmark','value':0,'source':'https://huggingface.co/org/a/blob/sha/README.md'}]}
        snapshot={'adapters':[a,{'id':'org/unrelated','claims':[{'value':99}]}],'baselines':[]}
        api=Mock()
        with patch('dataset_store.ensure_dataset'):
            publish_snapshot(api,snapshot,{'task':'refresh'})
        ops=api.create_commit.call_args.kwargs['operations'];files={op.path_in_repo:op for op in ops}
        self.assertIn('snapshot.json',files);self.assertIn('data/claims.jsonl',files)
        rows=list(measurement_rows(snapshot));self.assertEqual(len(rows),1);self.assertEqual(rows[0]['value'],0);self.assertIn('/sha/',rows[0]['source'])

class ScheduleTests(unittest.TestCase):
    def test_existing_schedule_is_not_duplicated_or_other_jobs_modified(self):
        def job(task,num):return SimpleNamespace(id=num,job_spec=SimpleNamespace(labels={'project':'harness-adapters-radar','task':task},environment={'RADAR_CODE_REVISION':'a'*40}),schedule='@daily',suspend=False)
        api=Mock();api.list_scheduled_jobs.return_value=[job('refresh','1'),job('tag-prs','2')]
        rows=install(api,'owner','secret','a'*40,'@daily','@daily')
        self.assertEqual(len(rows),2);api.create_scheduled_uv_job.assert_not_called()

    def test_new_jobs_pin_code_and_put_token_in_secrets(self):
        api=Mock();api.list_scheduled_jobs.return_value=[];api.create_scheduled_uv_job.return_value=SimpleNamespace(id='1')
        install(api,'owner','secret','a'*40,'@daily','@weekly')
        for call in api.create_scheduled_uv_job.call_args_list:
            kw=call.kwargs;self.assertEqual(kw['secrets'],{'HF_TOKEN':'secret'});self.assertNotIn('HF_TOKEN',kw['env']);self.assertFalse(kw['concurrency']);self.assertEqual(kw['env']['RADAR_CODE_REVISION'],'a'*40)

    def test_grant_check_matches_hub_token_scopes(self):
        def api(global_,user,org,role='fineGrained'):
            a=Mock();a.whoami.return_value={'name':'me','auth':{'accessToken':{'role':role,'fineGrained':{'global':global_,'scoped':[
                {'entity':{'type':'user','name':'me'},'permissions':user},{'entity':{'type':'org','name':'harness-hub'},'permissions':org}]}}}};return a
        check_grants(api(['discussion.write'],['inference.serverless.write'],['repo.write']))
        check_grants(api([],[],[],role='write'))
        for bad in [api(['discussion.write'],[],['repo.write']),api([],['inference.serverless.write'],['repo.write']),
                    api(['discussion.write'],['inference.serverless.write'],['repo.content.read']),api(['discussion.write','inference.serverless.write'],[],['repo.write']),
                    api(['discussion.write'],['inference.serverless.write'],['repo.write'],role='read')]:
            with self.assertRaises(ValueError):check_grants(bad)
