# /// script
# requires-python = ">=3.11"
# dependencies = ["huggingface-hub>=2.1,<3"]
# ///
"""Build base-model references from pinned harness-hub benchmark reports."""
import json
from pathlib import Path
import re
from huggingface_hub import hf_hub_download
from metrics import benchmark_name

METRIC = re.compile(r'(?:avg|pass)[@^]\d+|accuracy|resolved', re.I)
HARNESSES = {'pi':'pi','codex':'codex','hermes':'hermes','hermes agent':'hermes','hermes-agent':'hermes','opencode':'opencode','omp':'omp','claude-code':'claude-code','dsh':'dsh'}
def plain(value):
    return re.sub(r'[*`]', '', value).strip()
def cells(line):
    return [plain(s) for s in line.strip().strip('|').split('|')]
def harnesses(adapter):
    result={HARNESSES[h.lower()] for h in adapter.get('harnesses',[]) if h.lower() in HARNESSES}
    if not result:
        result={v for k,v in HARNESSES.items() if re.search(r'(?:^|[-_])'+re.escape(k)+r'(?:$|[-_])',adapter['id'].split('/')[-1],re.I)}
    return sorted(result)
def common(benchmark):
    return bool(re.fullmatch(r'Terminal-Bench(?: 2(?:\.1)?)?|SWE-bench(?: Pro| Verified| Lite)?',benchmark))
def from_card(adapter,card):
    """Only literal percentages in explicitly named base columns enter this pass."""
    bases=adapter.get('base_models',[])
    if len(bases)!=1:return []
    base=bases[0]; short=base.split('/')[-1].lower(); hs=harnesses(adapter)
    lines=card.splitlines(); claims=[]
    def add(h,bench,metric,value,context,line,header):
        if not h or not common(bench) or not metric or not 0<=value<=100:return
        claims.append(dict(base_model=base,harness=h,kind='benchmark',benchmark_group=bench,
            metric_group=metric,value=value,unit='%',context=context,statistic='mean',
            source=f"https://huggingface.co/{adapter['id']}/blob/{adapter['revision']}/README.md#L{line+1}",
            report_repo=adapter['id'],evidence=lines[line],header_evidence=header))
    for i,header in enumerate(lines[:-2]):
        if not header.strip().startswith('|') or not re.match(r'^\s*\|?\s*:?-{2,}',lines[i+1]):continue
        headers=cells(header)
        base_columns=[j for j,h in enumerate(headers) if h.lower() in {'base','base model',short} or re.search(r'(?:avg|pass)[@^]\d+:?\s*base\s*→',h,re.I)]
        if not base_columns:continue
        harness_col=next((j for j,h in enumerate(headers) if h.lower()=='harness'),None)
        bench_col=next((j for j,h in enumerate(headers) if h.lower() in {'benchmark','tasks'}),None)
        nearby='\n'.join(lines[max(0,i-18):i])
        for k in range(i+2,len(lines)):
            if not lines[k].strip().startswith('|'):break
            row=cells(lines[k])
            if len(row)!=len(headers):continue
            h=HARNESSES.get(row[harness_col].lower()) if harness_col is not None else hs[0] if len(hs)==1 else None
            label=row[bench_col] if bench_col is not None else row[0]
            benchmark=benchmark_name(label)
            if not common(benchmark) and bench_col is None:
                matches=list(re.finditer(r'Terminal[- ]Bench(?:\s*\d+(?:\.\d+)?)?|SWE[- ]bench\s*(?:Pro|Verified|Lite)?',nearby,re.I))
                if matches:benchmark=benchmark_name(matches[-1][0])
            for col in base_columns:
                match=re.match(r'^(\d+(?:\.\d+)?)\s*%',row[col])
                if not match:continue
                metric=METRIC.search(label+' '+headers[col])
                # Explicit pass@1 or one-attempt evaluation declarations apply to its results table.
                if not metric and re.search(r'pass@1|one attempt per task|single.attempt',nearby,re.I):metric=re.search(r'pass@1','pass@1')
                if not metric:continue
                context='; '.join(f'{headers[j]}: {row[j]}' for j in range(len(headers)) if headers[j].lower() in {'budget','effort','n','tasks'} and j!=bench_col)
                add(h,benchmark,metric[0].lower(),float(match[1]),context,k,header)
    # Grounded paired claims cover prose results and tables not handled above.
    parsed_keys={(c['benchmark_group'],c['metric_group']) for c in claims}
    if len(hs)==1:
        for c in adapter.get('claims',[]):
            if c.get('kind')!='benchmark' or c.get('unit')!='%' or c.get('base_value') is None or c.get('metric_group') not in {'avg@3','pass@3','pass^3','pass@1','resolved','accuracy'} or not common(c.get('benchmark_group','')):continue
            value=c['base_value']; literal=c.get('reported_base_value_text') or ''
            if not 0<=value<=100 or ('%' not in literal and value<1):continue
            if not re.search(r'base',c.get('comparator',''),re.I):continue
            if (c['benchmark_group'],c['metric_group']) not in parsed_keys:
                claims.append(dict(base_model=base,harness=hs[0],kind='benchmark',benchmark_group=c['benchmark_group'],metric_group=c['metric_group'],value=value,unit='%',context=c.get('context',''),statistic='mean',source=c['source'],report_repo=adapter['id'],evidence=c['evidence'],header_evidence=c.get('header_evidence')))
    return claims

def build(snapshot):
    grouped={};errors=[]
    for a in snapshot['adapters']:
        if not a['id'].startswith('harness-hub/') or a.get('base_model_relation')=='quantized' or re.search(r'GGUF|GPTQ|AWQ',a['id'],re.I):continue
        if not a.get('revision'):continue
        try:
            path=hf_hub_download(a['id'],'README.md',revision=a['revision'])
            claims=from_card(a,Path(path).read_text())
        except Exception as exc:
            errors.append({'repo':a['id'],'error':type(exc).__name__});continue
        for claim in claims:
            key=(claim['base_model'],claim['harness']);grouped.setdefault(key,[]).append(claim)
    rows=[]
    for (base,h),claims in sorted(grouped.items()):
        # Repeated overview/detailed tables and repeated release reports are one measurement.
        unique={}
        for c in claims:
            key=(c['benchmark_group'],c['metric_group'],c['value'],re.sub(r'\s+',' ',c.get('context','')).strip().lower())
            if key not in unique:unique[key]=c
        rows.append(dict(id=base+'::'+h,url='https://huggingface.co/'+base,base_models=[base],base_model=[base],harnesses=[h],status='ok',is_baseline=True,claims=list(unique.values())))
    snapshot['baselines']=rows
    snapshot['baseline_methodology']={'publisher':'harness-hub','aggregation':'Equal-weight mean of distinct reported base percentages by base model, harness and metric; repeated percentages for the same benchmark, metric and context are deduplicated across releases. Thinking settings/budgets can differ. No value is inferred for an unreported metric.','errors':errors}
    return snapshot
if __name__=='__main__':
    path=Path(__file__).parent/'data/radar.json';data=build(json.loads(path.read_text()));path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    print(f"Built {len(data['baselines'])} base/harness references, {sum(len(r['claims']) for r in data['baselines'])} measurements; {len(data['baseline_methodology']['errors'])} source errors")
