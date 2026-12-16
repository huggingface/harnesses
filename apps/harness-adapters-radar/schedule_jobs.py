# /// script
# requires-python = ">=3.11"
# dependencies = ["huggingface-hub>=2.1,<3"]
# ///
"""Install the two pinned cloud schedules, without storing credentials in code or job environments."""
import argparse
import json
from pathlib import Path
from huggingface_hub import HfApi,get_token
from huggingface_hub.utils import get_stored_tokens
from dataset_store import DATASET,SPACE

PROJECT='harness-adapters-radar'

# Prefills the minimum fine-grained permissions for both jobs on the Hub's new-token page.
NEW_TOKEN_URL=('https://huggingface.co/settings/tokens/new?tokenType=fineGrained&displayName=harness-adapters-automation'
    '&ownUserPermissions=inference.serverless.write&globalPermissions=discussion.write'
    '&orgs=harness-hub&orgPermissions=repo.content.read&orgPermissions=repo.write')

def check_grants(api,dataset=DATASET):
    """Reject tokens that cannot run both jobs. Inference and repo writes are scoped grants; PRs on others' repos need global discussion.write."""
    me=api.whoami();auth=me.get('auth',{}).get('accessToken',{})
    if auth.get('role')=='write':return
    if auth.get('role')!='fineGrained':raise ValueError('Automation token must be fine-grained or have the write role')
    fine=auth.get('fineGrained') or {};org=dataset.split('/')[0]
    def scoped(*names):return {p for s in fine.get('scoped',[]) if s.get('entity',{}).get('name') in names for p in s.get('permissions',[])}
    missing=[]
    if 'inference.serverless.write' not in scoped(me.get('name')):missing.append('Make calls to Inference Providers (your account)')
    if 'discussion.write' not in fine.get('global',[]):missing.append('Interact with discussions / Open PRs (public repos)')
    if not scoped(org,dataset,f'datasets/{dataset}')&{'repo.write','repo.content.write'}:missing.append(f'Write to {dataset}')
    if missing:raise ValueError('Automation token is missing: '+'; '.join(missing)+f'. Create one at {NEW_TOKEN_URL}')

def install(manager,namespace,token,revision,refresh_cron,tag_cron):
    if len(revision)!=40 or any(c not in '0123456789abcdef' for c in revision):raise ValueError('Pin a full Space commit SHA')
    existing=manager.list_scheduled_jobs(namespace=namespace)
    created=[]
    for task,schedule,timeout in [('refresh',refresh_cron,'2h'),('tag-prs',tag_cron,'45m')]:
        matches=[j for j in existing if (j.job_spec.labels or {}).get('project')==PROJECT and (j.job_spec.labels or {}).get('task')==task]
        if matches:
            if len(matches)!=1:raise RuntimeError('Duplicate project schedules require review')
            job=matches[0]
            saved_revision=job.job_spec.environment.get('RADAR_CODE_REVISION')
            if saved_revision!=revision:raise RuntimeError(f'{task} already pins a different release; suspend/replace that project schedule explicitly')
            if job.schedule!=schedule:job=manager.update_scheduled_job_schedule(scheduled_job_id=job.id,schedule=schedule,namespace=namespace)
            if job.suspend:manager.resume_scheduled_job(scheduled_job_id=job.id,namespace=namespace)
        else:
            job=manager.create_scheduled_uv_job(str(Path(__file__).parent/'automation_entry.py'),script_args=[task,'--dataset',DATASET],
                schedule=schedule,concurrency=False,suspend=False,flavor='cpu-basic',timeout=timeout,scheduling_timeout='15m',attempts=1,
                env={'RADAR_CODE_REPO':SPACE,'RADAR_CODE_REVISION':revision},secrets={'HF_TOKEN':token},
                labels={'project':PROJECT,'task':task},name=f'harness-adapters-{task}',namespace=namespace)
        next_run=getattr(getattr(job,'status',None),'next_job_run_at',None)
        created.append({'next_run':next_run.isoformat() if next_run else None,'task':task,'id':job.id,'namespace':namespace,'schedule':schedule,'code_revision':revision,
                        'url':f'https://huggingface.co/jobs/{namespace}/scheduled/{job.id}'})
    return created

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision',required=True)
    parser.add_argument('--refresh-cron',default='0 7 * * *')
    parser.add_argument('--tag-cron',default='0 8 * * *')
    args=parser.parse_args()
    tokens=get_stored_tokens();token=tokens.get('harness-adapters-automation') or tokens.get('harness-adapters-space')
    if not token:raise RuntimeError(f'A saved harness-adapters-automation token is required. Create one at {NEW_TOKEN_URL}')
    actor=HfApi(token=token);check_grants(actor)
    try:
        actor.list_scheduled_jobs(namespace='harness-hub');manager=actor;namespace='harness-hub'
    except Exception as exc:
        if getattr(getattr(exc,'response',None),'status_code',None) not in {401,403}:raise
        manager=HfApi();namespace=manager.whoami()['name'];manager.list_scheduled_jobs(namespace=namespace)
    jobs=install(manager,namespace,token,args.revision,args.refresh_cron,args.tag_cron)
    path=Path('.cache/automation-schedules.json');path.parent.mkdir(exist_ok=True,parents=True);path.write_text(json.dumps(jobs,indent=2)+'\n')
    print(json.dumps(jobs,indent=2))
if __name__=='__main__':main()
