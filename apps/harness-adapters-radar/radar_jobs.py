# /// script
# requires-python = ">=3.11"
# dependencies = ["huggingface-hub>=2.1,<3", "pyyaml>=6,<7", "jsonschema>=4,<5"]
# ///
"""Dataset-backed scheduled refreshes and evidence-based model-card tag PRs."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone,timedelta
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

from huggingface_hub import HfApi,CommitOperationAdd,hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from huggingface_hub.utils import get_stored_tokens
from baselines import build as build_baselines
from collect import collect_one,apply_curated
from dataset_store import DATASET,SPACE,publish_snapshot,json_bytes,ensure_dataset
from discovery import discover,annotate_families,is_harness_repo,parents,relation
from llm_extraction import ReadmeExtractor,DEFAULT_MODEL,DEFAULT_PROVIDER,PROMPT_VERSION
from tag_adapters import is_candidate,confirm_adapter,propose,TAG

ROOT=Path(__file__).resolve().parent
HARNESSES={'pi','codex','opencode','hermes','hermes-agent','omp','dsh','claude-code','openhands','openclaw'}
def now():return datetime.now(timezone.utc).isoformat()
def load_json(api,repo,path,default):
    try:return json.loads(Path(hf_hub_download(repo,path,repo_type='dataset',token=api.token)).read_text())
    except EntryNotFoundError:return default

def as_info(a):
    metadata={'base_model':a.get('base_model',[]),'base_model_relation':a.get('base_model_relation','unspecified')}
    return SimpleNamespace(id=a['id'],sha=a.get('revision'),tags=a.get('tags',[]),card_data=SimpleNamespace(to_dict=lambda:metadata),
        downloads=a.get('downloads',0),likes=a.get('likes',0),last_modified=None)

def current_metadata(info,old=None):
    a=dict(old or {});a.update(id=info.id,url=f'https://huggingface.co/{info.id}',revision=info.sha,
        base_model=parents(info),base_model_relation=relation(info),tags=info.tags or [],
        harnesses=sorted(set(info.tags or [])&HARNESSES),downloads=info.downloads or 0,likes=info.likes or 0,
        updated_at=info.last_modified.isoformat() if info.last_modified else None)
    a.setdefault('claims',[]);a.setdefault('mentions',[]);a.setdefault('status','pending');return a

def reusable(old,digest):
    ex=(old or {}).get('extraction',{})
    return bool(old and old.get('status') not in {'stale','error','pending'} and ex.get('engine')=='inference-providers'
        and ex.get('prompt_version')==PROMPT_VERSION and ex.get('model')==DEFAULT_MODEL and ex.get('provider')==DEFAULT_PROVIDER
        and ex.get('readme_sha256')==digest and not ex.get('chunk_errors'))

def refresh_one(api,info,old,extractor,evidence=None,no_inference=False):
    a=current_metadata(info,old)
    if old and old.get('harness_evidence') and not a['harnesses']:a['harnesses']=old.get('harnesses',[])
    if evidence:
        a['harness_evidence']=evidence;a['harnesses']=sorted(set(a['harnesses'])|set(evidence['harnesses']))
    try:
        card=Path(hf_hub_download(info.id,'README.md',revision=info.sha,token=api.token)).read_text()
        digest=hashlib.sha256(card.encode()).hexdigest()
        if reusable(old,digest):
            a['extraction']={**old['extraction'],'cache_hit':True,'last_checked_at':now()};return a,'reused'
        if no_inference:return a,'needs-extraction'
        attempt=(old or {}).get('extraction_attempt',{})
        if attempt.get('readme_sha256')==digest and attempt.get('completed_at'):
            if datetime.now(timezone.utc)-datetime.fromisoformat(attempt['completed_at'])<timedelta(days=7):return a,'retry-cooldown'
        metadata=info.card_data.to_dict() if info.card_data else {}
        claims,ex=extractor.extract(card,metadata,info.id,info.sha)
        a.update(claims=claims,extraction=ex,status='partial' if ex.get('rejected_claims') or ex.get('chunk_errors') else 'ok',
                 readme_url=f'https://huggingface.co/{info.id}/blob/{info.sha}/README.md')
        a.pop('extraction_attempt',None);return a,'extracted'
    except Exception as exc:
        a['status']='stale' if old else 'error'
        a['extraction_attempt']={'status':'failed','completed_at':now(),'error':type(exc).__name__}
        if 'digest' in locals():a['extraction_attempt']['readme_sha256']=digest
        return a,'failed'

def inventory(api,previous):
    config=json.loads((ROOT/'adapters.json').read_text())
    fresh,reasons,errors=discover(api,config.get('tags',[TAG,'harness-adapters']),config.get('repos',[]),lineage_depth=1,workers=8)
    # Previously confirmed untagged adapters remain eligible even if not reached this run.
    old={a['id']:a for a in previous['adapters']}
    for repo,a in old.items():
        if is_harness_repo(a) and repo not in fresh:
            try:fresh[repo]=api.model_info(repo);reasons.setdefault(repo,set()).update(a.get('discovered_by',[]))
            except Exception as exc:errors.append({'repo':repo,'stage':'metadata','error':type(exc).__name__})
    private_ids={repo for repo,info in fresh.items() if getattr(info,'private',False)}
    config['_private_ids']=private_ids
    fresh={repo:info for repo,info in fresh.items() if repo not in private_ids}
    tagged={repo for repo,info in fresh.items() if set(info.tags or [])&{TAG,'harness-adapters'}}
    return fresh,reasons,errors,tagged,config

def confirmation(api,info,tagged):
    if not is_candidate(info,tagged):return None
    path=hf_hub_download(info.id,'README.md',revision=info.sha,token=api.token)
    return confirm_adapter(info,Path(path).read_text(),tagged)

def refresh(api,previous,*,dry_run=False,no_inference=False,max_repos=None,workers=4,checkpoint=None):
    fresh,reasons,errors,tagged,config=inventory(api,previous)
    old={a['id']:a for a in previous['adapters'] if a['id'] not in config.get('_private_ids',set())};confirmations={}
    candidates=[info for repo,info in fresh.items() if repo not in tagged and is_candidate(info,tagged)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs={pool.submit(confirmation,api,info,tagged):info for info in candidates}
        for f in as_completed(jobs):
            info=jobs[f]
            try:
                ev=f.result()
                if ev:
                    if not ev['harnesses']:
                        ev['harnesses']=sorted({h for parent in parents(info) if parent in fresh for h in (fresh[parent].tags or []) if h in HARNESSES})
                    confirmations[info.id]=ev
            except Exception as exc:errors.append({'repo':info.id,'stage':'confirmation','error':type(exc).__name__})
    targets=sorted(repo for repo,info in fresh.items() if repo in tagged or repo in confirmations or is_harness_repo(old.get(repo,{})))
    if not targets:raise RuntimeError('No harness repositories discovered; keeping the previous snapshot')
    if max_repos is not None:targets=targets[:max_repos]
    extractor=None if no_inference else ReadmeExtractor(concurrency=workers)
    adapters=dict(old);outcomes={};completed=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs={pool.submit(refresh_one,api,fresh[repo],old.get(repo),extractor,confirmations.get(repo),no_inference):repo for repo in targets}
        for f in as_completed(jobs):
            repo=jobs[f];a,outcome=f.result()
            a['discovered_by']=sorted(set(reasons.get(repo,[]))|set(old.get(repo,{}).get('discovered_by',[]))|({'readme:harness-adapter'} if repo in confirmations else set()))
            if outcome=='extracted':apply_curated(a,config.get('claims',{}).get(repo,[]))
            adapters[repo]=a;completed.append(a);outcomes[outcome]=outcomes.get(outcome,0)+1
            if checkpoint and len(completed)%10==0:checkpoint(completed)
            print(f'{repo}: {outcome}',flush=True)
    if checkpoint:checkpoint(completed)
    for repo,info in fresh.items():
        if repo not in adapters:
            a=current_metadata(info);a['discovered_by']=sorted(reasons.get(repo,[]));adapters[repo]=a
    infos={repo:as_info(a) for repo,a in adapters.items()};infos.update(fresh)
    entries=list(adapters.values());annotate_families(entries,infos)
    snapshot={**previous,'generated_at':now(),'adapters':sorted(entries,key=lambda a:a['id'].lower()),'errors':errors}
    for a in entries:
        if is_harness_repo(a) and a.get('status') in {'stale','error'}:snapshot['errors'].append({'repo':a['id'],'stage':'extraction','error':a.get('extraction_attempt',{}).get('error','IncompleteExtraction')})
    snapshot['extraction_coverage']={'total':sum(is_harness_repo(a) for a in entries),'processed':sum(is_harness_repo(a) and a.get('extraction',{}).get('engine')=='inference-providers' and a.get('status') not in {'stale','error'} and not a.get('extraction',{}).get('chunk_errors') for a in entries),'updated_at':now()}
    build_baselines(snapshot)
    report={'task':'refresh','completed_at':now(),'targets':len(targets),'outcomes':outcomes,'confirmed_untagged':len(confirmations),'metadata_errors':len(errors),'dry_run':dry_run,'no_inference':no_inference}
    if no_inference and not dry_run:raise ValueError('--no-inference is available only with --dry-run')
    return snapshot,report

def tag_prs(api,previous,state,*,dry_run=False,max_prs=25,max_repos=None):
    fresh,_,errors,tagged,_=inventory(api,previous)
    candidates=sorted((i for i in fresh.values() if is_candidate(i,tagged)),key=lambda i:i.id.lower())
    if max_repos is not None:candidates=candidates[:max_repos]
    results=[];opened=0;state=dict(state)
    for info in candidates:
        if opened>=max_prs:break
        if state.get(info.id,{}).get('status') in {'opened','existing-pr','open','closed','merged'}:
            results.append({'repo':info.id,'status':'tracked-pr'});continue
        try:
            card=Path(hf_hub_download(info.id,'README.md',revision=info.sha,token=api.token)).read_text()
            evidence=confirm_adapter(info,card,tagged)
            if not evidence:results.append({'repo':info.id,'status':'unconfirmed'});continue
            result={'repo':info.id,**propose(api,info,card,evidence,dry_run=dry_run)}
            if result['status'] in {'opened','would-open'}:opened+=1
            if not dry_run:state[info.id]={**result,'checked_at':now()}
            results.append(result)
        except Exception as exc:results.append({'repo':info.id,'status':'error','error':type(exc).__name__})
    report={'task':'tag-prs','completed_at':now(),'dry_run':dry_run,'candidates':len(candidates),'opened':opened,'results':results,'discovery_errors':errors}
    return state,report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=['refresh','tag-prs','seed'])
    parser.add_argument('--dataset',default=DATASET)
    parser.add_argument('--snapshot',type=Path)
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--no-inference',action='store_true')
    parser.add_argument('--max-repos',type=int)
    parser.add_argument('--max-prs',type=int,default=25)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--report',type=Path,default=ROOT/'.cache/automation-report.json')
    args=parser.parse_args()
    if args.no_inference and not args.dry_run:parser.error('--no-inference requires --dry-run')
    token=os.environ.get('HF_RADAR_TOKEN') or get_stored_tokens().get('harness-adapters-automation') or get_stored_tokens().get('harness-adapters-space') or os.environ.get('HF_TOKEN')
    api=HfApi(token=token)
    # In a remote Job, all Hub and Inference Providers calls share its supplied secret.
    if token:os.environ['HF_TOKEN']=token
    previous=json.loads(args.snapshot.read_text()) if args.snapshot else load_json(api,args.dataset,'snapshot.json',None)
    if not previous:raise RuntimeError('Seed the dataset before starting the scheduled jobs')
    if args.task=='seed':
        report={'task':'seed','completed_at':now(),'adapters':len(previous['adapters'])}
        if not args.dry_run:publish_snapshot(api,previous,report,args.dataset)
    elif args.task=='refresh':
        base_generation=previous['generated_at']
        checkpoint_data=load_json(api,args.dataset,'state/refresh_checkpoint.json',{})
        if checkpoint_data.get('base_generated_at')==base_generation:
            recovered={a['id']:a for a in previous['adapters']}
            recovered.update({a['id']:a for a in checkpoint_data.get('adapters',[])})
            previous={**previous,'adapters':list(recovered.values())}
        def save_checkpoint(entries):
            payload={'base_generated_at':base_generation,'updated_at':now(),'adapters':entries}
            api.upload_file(repo_id=args.dataset,repo_type='dataset',path_in_repo='state/refresh_checkpoint.json',path_or_fileobj=json_bytes(payload),commit_message='Checkpoint completed README extractions')
        snapshot,report=refresh(api,previous,dry_run=args.dry_run,no_inference=args.no_inference,max_repos=args.max_repos,workers=args.workers,checkpoint=None if args.dry_run else save_checkpoint)
        if not args.dry_run:publish_snapshot(api,snapshot,report,args.dataset)
    else:
        state=load_json(api,args.dataset,'state/tag_prs.json',{})
        state,report=tag_prs(api,previous,state,dry_run=args.dry_run,max_prs=args.max_prs,max_repos=args.max_repos)
        if not args.dry_run:
            stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            api.create_commit(repo_id=args.dataset,repo_type='dataset',operations=[CommitOperationAdd(path_in_repo='state/tag_prs.json',path_or_fileobj=json_bytes(state)),CommitOperationAdd(path_in_repo=f'runs/tag-prs/{stamp}.json',path_or_fileobj=json_bytes(report))],commit_message='Record harness-adapter tag PR proposals')
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in {'results','discovery_errors'}},indent=2))
    if report.get('outcomes',{}).get('failed') or any(r.get('status')=='error' for r in report.get('results',[])):return 2
    return 0
if __name__=='__main__':raise SystemExit(main())
