"""Atomic publication of attributed adapter measurements to a dedicated Hub dataset."""
import hashlib
import json
from datetime import datetime, timezone
from huggingface_hub import CommitOperationAdd, hf_hub_download
from discovery import is_harness_repo

DATASET='harness-hub/harness-adapters-radar'
SPACE='harness-hub/harness-adapters-radar'

def json_bytes(value):
    return (json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()

def jsonl(rows):
    return b''.join(json_bytes(row) for row in rows)

def measurement_rows(snapshot, baseline=False):
    for a in snapshot.get('baselines' if baseline else 'adapters',[]):
        if not baseline and not is_harness_repo(a):continue
        for c in a['claims']:
            row={k:c.get(k) for k in ['kind','benchmark','benchmark_group','metric','metric_group','value','unit','base_value','relative_value','statistic','context','comparator','source','evidence','header_evidence','method','extraction_model','extraction_provider']}
            row.update(repo_id=a['id'],base_models=a.get('base_models',[]),harnesses=a.get('harnesses',[]),status=a.get('status','ok'),is_baseline=baseline)
            row['claim_id']=hashlib.sha256(json_bytes(row)).hexdigest()
            yield row

def adapter_rows(snapshot):
    for a in snapshot['adapters']:
        if is_harness_repo(a):
            yield dict(repo_id=a['id'],url=a['url'],revision=a.get('revision'),base_models=a.get('base_models',[]),
                       harnesses=a.get('harnesses',[]),tags=a.get('tags',[]),status=a.get('status'),
                       claim_count=len(a['claims']),downloads=a.get('downloads',0),updated_at=a.get('updated_at'),
                       extraction_model=a.get('extraction',{}).get('model'),extraction_provider=a.get('extraction',{}).get('provider'))

DATASET_CARD='''---
pretty_name: Harness Adapter Results
language:
- en
tags:
- harness-adapter
- evaluation
- benchmark
configs:
- config_name: claims
  data_files:
  - split: train
    path: data/claims.jsonl
- config_name: adapters
  data_files:
  - split: train
    path: data/adapters.jsonl
- config_name: baselines
  data_files:
  - split: train
    path: data/baselines.jsonl
---
# Harness Adapter Results

Publisher-reported measurements collected from public Hugging Face model READMEs.
The [Harness Adapters Space](https://huggingface.co/spaces/harness-hub/harness-adapters-radar) reads `snapshot.json` directly.

`data/claims.jsonl` contains model benchmark scores, tool counts, output tokens and explicit speeds, with pinned evidence and extraction provenance. `data/adapters.jsonl` lists harness repositories and collection status. `data/baselines.jsonl` contains base-model references sourced from `harness-hub`. The complete discovery inventory remains in `snapshot.json`; broad lineage candidates are not automatically labeled harness adapters.

A daily scheduled Job discovers repositories and reuses unchanged README extractions. New/changed READMEs are processed through Hugging Face Inference Providers. Failed refreshes preserve prior successful claims and record stale status. These are attributed claims, not independently reproduced results. Source model cards retain their original licenses.

A separate daily Job proposes the `harness-adapter` tag through model-card PRs for confirmed adapters. `state/tag_prs.json` and `runs/tag-prs/` record its outcomes. Closed or existing tag PRs are not reopened automatically.

Job code and operating instructions are in the [Space repository](https://huggingface.co/spaces/harness-hub/harness-adapters-radar/tree/main).
'''

def ensure_dataset(api, repo=DATASET):
    if not api.repo_exists(repo,repo_type='dataset'):
        api.create_repo(repo,repo_type='dataset',private=False)
        api.upload_file(repo_id=repo,repo_type='dataset',path_in_repo='README.md',path_or_fileobj=DATASET_CARD.encode(),commit_message='Initialize Harness Adapter Results')
    else:
        # Do not publish into an unrelated dataset that happens to use this name.
        from pathlib import Path
        path=hf_hub_download(repo,'README.md',repo_type='dataset',token=api.token)
        if 'pretty_name: Harness Adapter Results' not in Path(path).read_text():
            raise ValueError(f'{repo} is not the Harness Adapter Results dataset')

def publish_snapshot(api,snapshot,report,repo=DATASET):
    ensure_dataset(api,repo)
    files={'snapshot.json':json_bytes(snapshot),'data/adapters.jsonl':jsonl(adapter_rows(snapshot)),
           'data/claims.jsonl':jsonl(measurement_rows(snapshot)),'data/baselines.jsonl':jsonl(measurement_rows(snapshot,True)),
           'runs/latest-refresh.json':json_bytes(report)}
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    files[f'runs/refresh/{stamp}.json']=json_bytes(report)
    return api.create_commit(repo_id=repo,repo_type='dataset',operations=[CommitOperationAdd(path_in_repo=p,path_or_fileobj=v) for p,v in files.items()],commit_message='Refresh attributed harness adapter measurements')
