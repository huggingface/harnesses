# /// script
# requires-python = ">=3.11"
# dependencies = ["huggingface-hub>=2.1,<3", "pyyaml>=6,<7", "jsonschema>=4,<5"]
# ///
"""Revalidate saved LLM responses against cached READMEs without new inference."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from huggingface_hub import hf_hub_download
from collect import apply_curated
from discovery import is_harness_repo
from llm_extraction import PROMPT_VERSION, resolve_quote, validate_claim
from metrics import enrich_claim, metric_name

ROOT=Path(__file__).resolve().parent


def artifacts(cache_dir):
    grouped=defaultdict(list)
    for path in [*cache_dir.glob('*.json'),*(cache_dir/'failures').glob('*.json')]:
        data=json.loads(path.read_text())
        if data.get('extraction',{}).get('prompt_version')!=PROMPT_VERSION:
            continue
        repo,revision=data.get('repository'),data.get('revision')
        if not repo and data.get('claims'):
            source=data['claims'][0].get('source','')
            match=re.match(r'https://huggingface.co/(.+?)/blob/([^/]+)/README.md',source)
            if match: repo,revision=match.groups()
        if repo and revision and 'raw_claims' in data:
            grouped[repo].append((revision,data))
    return grouped


def revalidate(snapshot, cache_dir, config):
    grouped=artifacts(cache_dir)
    targets=[a for a in snapshot['adapters'] if is_harness_repo(a)]
    target_ids={a['id'] for a in targets}
    errors=[e for e in snapshot.get('errors',[]) if e.get('repo') not in target_ids or e.get('stage')=='metadata']
    inspected=recovered=0
    for adapter in targets:
        choices=grouped.get(adapter['id'],[])
        if choices:
            matching=[item for item in choices if item[0]==adapter.get('revision')]
            # Stale entries retain an older revision; inspect their newest attempted source.
            if adapter.get('status') in {'stale','error'} or not matching:
                matching=choices
            revision,artifact=max(matching,key=lambda item:item[1]['extraction'].get('completed_at',''))
            try:
                path=hf_hub_download(adapter['id'],'README.md',revision=revision,local_files_only=True)
                card=Path(path).read_text()
                valid,rejected,details=[],[],[]
                metadata=artifact['extraction']
                for item in artifact['raw_claims']:
                    raw=item['claim'];offset=item['offset'];part=card[offset:offset+item.get('length',len(card))]
                    try:
                        resolve_quote(part,raw['evidence'])
                        if raw.get('header_evidence'): resolve_quote(part,raw['header_evidence'])
                        valid.append(validate_claim(raw,card,offset,adapter['id'],revision,metadata['model'],metadata['provider']))
                    except ValueError as exc:
                        rejected.append(str(exc))
                        details.append({'kind':raw['kind'],'metric':raw['metric'],'metric_group':metric_name(raw['metric'],raw['kind']),
                                        'value_text':raw['value_text'],'reason':str(exc)})
                unique={json.dumps([c['source'],c['kind'],c['metric_group'],c['unit'],c['value'],c.get('base_value')]):c for c in valid}
                inspected+=1
                if unique or (not artifact['raw_claims'] and not metadata.get('chunk_errors')):
                    recovered+=int(adapter.get('status') in {'error','stale'})
                    adapter.update(claims=list(unique.values()),revision=revision,status='partial' if rejected or metadata.get('chunk_errors') else 'ok',
                        readme_url=f"https://huggingface.co/{adapter['id']}/blob/{revision}/README.md",
                        extraction={**metadata,'cache_hit':True,'revalidated_at':datetime.now(timezone.utc).isoformat(),
                                    'rejected_claims':rejected,'rejected_details':details})
                    adapter.pop('extraction_attempt',None)
                    apply_curated(adapter,config.get('claims',{}).get(adapter['id'],[]))
                else:
                    adapter['status']='stale'
                    adapter['extraction_attempt']={**metadata,'status':'failed','revision':revision,
                                                    'rejected_claims':rejected,'rejected_details':details}
            except Exception as exc:
                errors.append({'repo':adapter['id'],'stage':'revalidation','error':type(exc).__name__})
        if adapter.get('status') in {'stale','error'}:
            errors.append({'repo':adapter['id'],'stage':'extraction','error':'IncompleteExtraction'})
        elif adapter.get('extraction',{}).get('chunk_errors'):
            errors.append({'repo':adapter['id'],'stage':'extraction','error':'IncompleteChunks','count':len(adapter['extraction']['chunk_errors'])})
        elif adapter.get('extraction',{}).get('rejected_claims'):
            errors.append({'repo':adapter['id'],'stage':'validation','error':'RejectedClaims',
                           'count':len(adapter['extraction']['rejected_claims'])})
    for adapter in snapshot['adapters']:
        adapter['claims']=[enrich_claim(c) for c in adapter['claims']]
    report=dict(total=len(targets),processed=sum(a.get('extraction',{}).get('engine')=='inference-providers' and a.get('status') not in {'stale','error'} and not a.get('extraction',{}).get('chunk_errors') for a in targets),
                statuses=dict(Counter(a.get('status','unknown') for a in targets)),
                with_claims=sum(bool(a['claims']) for a in targets),
                no_claims_found=sum(not a['claims'] and a.get('status')=='ok' for a in targets),
                claim_kinds=dict(Counter(c['kind'] for a in targets for c in a['claims'])),
                failed_repos=[a['id'] for a in targets if a.get('status') in {'stale','error'}],
                cached_responses_revalidated=inspected,failures_recovered=recovered,
                validated_at=datetime.now(timezone.utc).isoformat())
    snapshot.update(errors=errors,extraction_coverage=report,generated_at=datetime.now(timezone.utc).isoformat())
    return snapshot,report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot',type=Path,default=ROOT/'data/radar.json')
    parser.add_argument('--output',type=Path,default=ROOT/'data/radar.json')
    parser.add_argument('--cache-dir',type=Path,default=ROOT/'.cache/extraction')
    args=parser.parse_args()
    snapshot,report=revalidate(json.loads(args.snapshot.read_text()),args.cache_dir,json.loads((ROOT/'adapters.json').read_text()))
    from baselines import build as build_baselines
    build_baselines(snapshot)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temporary=args.output.with_suffix('.tmp');temporary.write_text(json.dumps(snapshot,ensure_ascii=False,indent=2)+'\n');temporary.replace(args.output)
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
