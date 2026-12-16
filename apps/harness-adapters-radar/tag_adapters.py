"""Evidence-based, duplicate-aware proposals for the canonical harness-adapter tag."""
import re
import yaml
from huggingface_hub import CommitOperationAdd
from discovery import parents,relation

TAG='harness-adapter'
PR_TITLE='Add harness-adapter tag to model card'
MARKER='<!-- harness-adapters-radar:tag:v1 -->'
HARNESSES={'pi':r'\bpi(?:[- ]coding[- ]agent| harness)\b|earendil-works/pi|badlogic/pi-mono',
           'hermes':r'\bhermes(?:[- ]agent| harness)\b|NousResearch/hermes-agent',
           'opencode':r'\bopencode\b','codex':r'\bcodex(?: CLI| harness| agent)\b',
           'omp':r'\boh[- ]my[- ]pi\b|\bomp harness\b|can1357/oh-my-pi',
           'claude-code':r'\bclaude[- ]code\b','openhands':r'\bopenhands\b','openclaw':r'\bopenclaw\b',
           'dsh':r'\bdeepseek harness\b|\bdsh harness\b'}

def frontmatter(card):
    match=re.match(r'\A(?:\ufeff)?---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|$)',card,re.S)
    if not match:
        if card.lstrip('\ufeff').startswith('---\n') or card.lstrip('\ufeff').startswith('---\r\n'):raise ValueError('Unterminated model-card metadata')
        return {},None
    data=yaml.safe_load(match[1]) or {}
    if not isinstance(data,dict):raise ValueError('Model-card metadata is not a mapping')
    return data,match

def add_tag(card):
    """Edit only the tags block; preserve every unrelated metadata/body byte."""
    data,match=frontmatter(card);tags=data.get('tags',[])
    if not isinstance(tags,list) or any(not isinstance(t,str) for t in tags):raise ValueError('Unsupported tags metadata')
    if TAG in tags:return card
    nl='\r\n' if '\r\n' in card else '\n'
    if match is None:return f'---{nl}tags:{nl}- {TAG}{nl}---{nl}'+card
    text=match[1]
    # Reject duplicate keys and nonstandard tags declarations rather than rewriting the card.
    if len(re.findall(r'^tags\s*:',text,re.M))>1:raise ValueError('Duplicate tags keys')
    line=re.search(r'^tags\s*:[^\r\n]*',text,re.M)
    if line:
        # YAML aliases/anchors can be referenced elsewhere; leave those cards for a person.
        if re.search(r'[&*]',line[0]):raise ValueError('Anchored tags require manual editing')
        start=line.start();end=line.end()
        for following in re.finditer(r'[^\r\n]+(?:\r?\n|$)',text[line.end():]):
            raw=following[0]
            if not raw.strip() or raw.lstrip().startswith('#'):continue
            if raw[0] not in ' \t-' :break
            end=line.end()+following.end()
        # Only replace the YAML tags value when all captured lines belong to that list.
        suffix=text[end:]
        if suffix.startswith(nl):suffix=suffix[len(nl):]
        block='tags:'+nl+''.join('- '+yaml.safe_dump(t,default_flow_style=True).splitlines()[0]+nl for t in [*tags,TAG])
        text=text[:start]+block+suffix
        if text.endswith(nl):text=text[:-len(nl)]
    else:text+=nl+'tags:'+nl+'- '+TAG
    result=card[:match.start(1)]+text+card[match.end(1):]
    after,_=frontmatter(result)
    if after!={**data,'tags':[*tags,TAG]}:raise ValueError('Tag edit changed unrelated metadata')
    if result[frontmatter(result)[1].end():]!=card[match.end():]:raise ValueError('Tag edit changed the model-card body')
    return result

def is_candidate(info,tagged):
    tags=set(getattr(info,'tags',None) or [])
    if TAG in tags:return False
    if tags & {'harness-adapters'} or set(parents(info))&tagged:return True
    if relation(info) not in {'adapter','finetune','merge','quantized'}:return False
    name=info.id.split('/')[-1].lower()
    return bool(tags & set(HARNESSES) or re.search(r'(?:harness|(?:^|[-_])(?:pi|omp|dsh|hermes|opencode|codex|claude-code)(?:$|[-_]))',name))

def confirm_adapter(info,card,tagged):
    metadata,_=frontmatter(card)
    if TAG in (metadata.get('tags') or []):return None
    if not parents(info):return None
    # Metadata-defined descendants of a positively tagged harness adapter inherit it.
    inherited=sorted(set(parents(info))&tagged)
    hs=[h for h,p in HARNESSES.items() if re.search(p,card,re.I)]
    if inherited and relation(info) in {'adapter','finetune','merge','quantized'}:
        return {'reason':'declared-parent','evidence':'Declared base_model: '+', '.join(inherited),'harnesses':hs}
    # An explicit description of this model as a harness adapter, outside quoted examples/code.
    prose=re.sub(r'```.*?```','',card,flags=re.S)
    paragraphs=re.split(r'\n\s*\n',prose)
    for paragraph in paragraphs:
        text=re.sub(r'[*`_]','',paragraph)
        if re.search(r'\bharness[- ]adapters?\b',text,re.I) and not re.search(r'not (?:a |an? )?harness[- ]adapter',text,re.I):
            if relation(info) in {'adapter','finetune','merge','quantized'} or metadata.get('library_name')=='peft':
                return {'reason':'explicit-readme','evidence':paragraph.strip()[:1200],'harnesses':hs}
    # Require explicit harness-specific training, not generic serving instructions.
    for paragraph in paragraphs:
        text=re.sub(r'[*`_]','',paragraph)
        for h,p in HARNESSES.items():
            if re.search(r'\b(?:trained|fine[- ]tuned|optimized|optimised)\b[^.!?\n]{0,40}\b(?:for|under|with|on)\s+(?:the\s+)?(?:'+p+r')',text,re.I) and re.search(r'\b(?:adapter|LoRA)\b',text,re.I):
                if relation(info) in {'adapter','finetune'} or metadata.get('library_name')=='peft':
                    return {'reason':'harness-training','evidence':paragraph.strip()[:1200],'harnesses':[h]}
    return None

def prior_tag_pr(api,repo):
    for discussion in api.get_repo_discussions(repo,discussion_type='pull_request'):
        if re.search(r'harness[- ]adapters?',discussion.title,re.I):
            return {'status':str(discussion.status),'url':f'https://huggingface.co/{repo}/discussions/{discussion.num}'}
    return None

def propose(api,info,card,evidence,*,dry_run=False):
    edited=add_tag(card)
    if edited==card:return {'status':'already-tagged'}
    prior=prior_tag_pr(api,info.id)
    if prior:return {'status':'existing-pr',**prior}
    if dry_run:return {'status':'would-open','evidence':evidence}
    source=f'https://huggingface.co/{info.id}/blob/{info.sha}/README.md'
    description=f'''{MARKER}
## Summary

```diff
 tags:
+ - harness-adapter
```

Adds this repository to harness-adapter discovery used by [Harness Adapters](https://huggingface.co/spaces/harness-hub/harness-adapters-radar).

## Evidence

- **Before:** `harness-adapter` is absent from the model-card tags.
- **After:** the tag is added; all other metadata and the README body are preserved.
- **Basis:** {evidence['reason']}. [Pinned model card]({source}).

> {evidence['evidence'].replace(chr(10), chr(10)+'> ')}

## Merge Danger

**Door:** two-way. Remove the tag to undo.

**Blast Radius:** metadata.
'''
    commit=api.create_commit(repo_id=info.id,operations=[CommitOperationAdd(path_in_repo='README.md',path_or_fileobj=edited.encode())],
        commit_message=PR_TITLE,commit_description=description,parent_commit=info.sha,create_pr=True)
    return {'status':'opened','url':commit.pr_url,'source_revision':info.sha,'evidence':evidence}
