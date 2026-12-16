'use strict';
const $ = id => document.getElementById(id);
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const safeUrl = value => { try { const u = new URL(value); return u.protocol === 'https:' && u.hostname === 'huggingface.co' ? esc(u.href) : '#'; } catch { return '#'; } };
const fmt = value => Number(value).toLocaleString(undefined, {maximumFractionDigits:1});
const {summarize,isHarnessRepo}=RadarMetrics;
const columns=RadarMetrics.columns.filter(c=>c.key!=='tps');
let data, identities={profiles:{},harnesses:{}}, visible=[], selectedBase='', selectedOrg='', selectedHarness='';
let baseOptions=[];
const families = a => a.base_models?.length ? a.base_models : ['Unspecified'];
const scopedAdapters = () => data.adapters.filter(isHarnessRepo);
const scopedEntries = () => [...scopedAdapters(),...(data.baselines||[])];
const inBase = a => !selectedBase || families(a).includes(selectedBase);
const isEfficiency = kind => ['tool_calls', 'output_tokens'].includes(kind);
function avatar(identity, label) {
  const path=identity?.image;
  return path && /^assets\/avatars\/[a-zA-Z0-9_.-]+$/.test(path) ? `<img class="avatar" src="${esc(path)}" alt="${esc(label)}" width="26" height="26" loading="lazy">` : `<span class="avatar initials" role="img" aria-label="${esc(label)}">${esc(label.slice(0,2).toUpperCase())}</span>`;
}
function baseCell(a) {
  return families(a).map(base=>`<a class="identity" href="${safeUrl('https://huggingface.co/'+base)}" target="_blank" rel="noopener">${avatar(identities.profiles[base.split('/')[0]],base.split('/')[0])}<span>${esc(base.split('/').pop())}</span></a>`).join('');
}
function reportedHarnesses(a, seen=new Set()) {
  if(seen.has(a.id))return [];
  seen.add(a.id);
  if(a.harnesses?.length)return a.harnesses;
  const parents=Array.isArray(a.base_model)?a.base_model:[a.base_model];
  return parents.flatMap(id=>{const parent=data.adapters.find(item=>item.id===id);return parent?reportedHarnesses(parent,seen):[];});
}
function harnessesFor(a) {
  const names=[...new Set(reportedHarnesses(a).map(h=>h==='hermes-agent'?'hermes':h))];
  if(!names.length) for(const key of Object.keys(identities.harnesses)) if(key!=='hermes-agent'&&new RegExp('(?:^|[-_])'+key+'(?:$|[-_])','i').test(a.id.split('/').pop())) names.push(key);
  return names;
}
function harnessCell(a) {
  return harnessesFor(a).map(h=>{const identity=identities.harnesses[h]; return `<span class="identity" title="${esc(identity?.label||h)}">${avatar(identity,identity?.label||h)}<span>${esc(identity?.label||h)}</span></span>`;}).join('') || '<span class="muted">Unspecified</span>';
}
const commonClaims = a => RadarMetrics.commonClaims(a.claims).filter(c=>c.kind!=='tps');
const hasMetrics = a => columns.some(c=>summarize(commonClaims(a))[c.key].count);
function renderFilters() {
  const adapters=scopedEntries().filter(hasMetrics);
  const counts=new Map();
  for(const a of adapters) for(const base of families(a)) {
    const org=base.split('/')[0], model=data.adapters.find(item=>item.id===base);
    if(!base.includes('/')||!identities.profiles[org]?.organization||!model||isHarnessRepo(model)||['adapter','finetune','quantized'].includes(model.base_model_relation))continue;
    counts.set(base,(counts.get(base)||0)+1);
  }
  baseOptions=[...counts].sort((a,b)=>a[0].localeCompare(b[0]));
  const orgs=[...new Set(baseOptions.map(([base])=>base.split('/')[0]))];
  const option=(base,count)=>`<button type="button" data-base="${esc(base)}" aria-pressed="${base===selectedBase&&!selectedOrg}">${avatar(identities.profiles[base.split('/')[0]],base.split('/')[0])}<span>${esc(base.split('/').pop())}</span><span class="pill-count">${count}</span></button>`;
  $('base-summary').innerHTML=selectedBase?`${avatar(identities.profiles[selectedBase.split('/')[0]],selectedBase.split('/')[0])}<span>${esc(selectedBase.split('/').pop())}</span>`:selectedOrg?`${avatar(identities.profiles[selectedOrg],selectedOrg)}<span>${esc(selectedOrg)}</span>`:'<span class="all-models">◉</span><span>All base models</span>';
  $('base-options').innerHTML=`<button type="button" data-base="" aria-pressed="${!selectedBase&&!selectedOrg}">All base models</button>`+orgs.map(org=>`<div class="org-options"><button type="button" class="org-option" data-org="${esc(org)}" aria-pressed="${selectedOrg===org}">${avatar(identities.profiles[org],org)}<strong>${esc(org)}</strong></button>${baseOptions.filter(([base])=>base.startsWith(org+'/')).map(([base,count])=>option(base,count)).join('')}</div>`).join('');
  const harnesses=[...new Set(adapters.flatMap(harnessesFor))].sort((a,b)=>(identities.harnesses[a]?.label||a).localeCompare(identities.harnesses[b]?.label||b));
  $('harness-summary').innerHTML=selectedHarness?`${avatar(identities.harnesses[selectedHarness],identities.harnesses[selectedHarness]?.label||selectedHarness)}<span>${esc(identities.harnesses[selectedHarness]?.label||selectedHarness)}</span>`:'<span class="all-models">◈</span><span>All harnesses</span>';
  $('harness-options').innerHTML=`<button type="button" data-harness="" aria-pressed="${!selectedHarness}">All harnesses</button>`+harnesses.map(h=>`<button type="button" data-harness="${esc(h)}" aria-pressed="${selectedHarness===h}">${avatar(identities.harnesses[h],identities.harnesses[h]?.label||h)}<span>${esc(identities.harnesses[h]?.label||h)}</span></button>`).join('');
}
function modelCell(a) {
  const model=a.is_baseline?a.base_models[0]:a.id;
  const owner=model.split('/')[0];
  return `<a class="model-link identity" href="${safeUrl(a.url)}" target="_blank" rel="noopener">${avatar(identities.profiles[owner],owner)}<strong>${esc(model)}</strong>${a.is_baseline?'<span class="baseline-badge">Base · harness-hub</span>':''}</a>`;
}
const missingLabels={
  range_only:['Range only','The README reports a range rather than a mean; no midpoint is invented for this average.'],
  prefill_only:['Prefill only','Only prompt-processing speed was captured. It is not treated as decoding TPS.'],
  not_reported:['Not found','No matching value was captured in this README; it may be unreported, linked elsewhere, or absent from the extraction.'],
  different_metric:['Other evals','This model has evaluation results, but this particular metric was not captured. Other scores are kept separate.'],
  base_missing:['Base missing','A count was reported, but a paired base value or a declared reduction is needed to calculate percent of base.'],
  median_only:['Median only','Only median measurements were captured. They are excluded from mean efficiency.'],
  scale_unknown:['Scale unclear','A score exists but its reported scale does not match this column; no percentage conversion was assumed.'],
  unscoped:['Unscoped','This efficiency statement has insufficient evaluation scope for this aggregate.'],
  not_extracted:['Not extracted','This repository has not yet been processed by the LLM extractor.'],
  refresh_failed:['Refresh failed','The latest extraction failed; previous successful measurements were preserved.'],
  incomplete:['Incomplete','Some proposed claims failed source validation. The raw collection contains details.']
};
function missingCell(adapter, summary, key) {
  if(adapter.is_baseline)return '<span class="missing-metric" title="No baseline for this metric in the selected harness-hub reports.">Not reported</span>';
  let reason=summary.reason || 'not_reported';
  const range=(adapter.extraction?.rejected_details || []).some(c=>c.kind===key && /\d\s*[–-]\s*\d/.test(c.value_text));
  if(range&&reason==='not_reported') reason='range_only';
  if(['error','stale'].includes(adapter.status)) reason='refresh_failed';
  else if(reason==='not_reported'&&adapter.extraction?.engine!=='inference-providers') reason='not_extracted';
  else if(reason==='not_reported'&&adapter.status==='partial') reason='incomplete';
  const [label,explanation]=missingLabels[reason] || missingLabels.not_reported;
  return `<span class="missing-metric" data-reason="${reason}" title="${esc(explanation)}" aria-label="${esc(label+': '+explanation)}">${esc(label)}</span>`;
}
let activeReference=null;
function hideReferenceScores() {
  if(activeReference)activeReference.removeAttribute('aria-describedby');
  activeReference=null;$('base-reference-tooltip').hidden=true;
}
function showReferenceScores(line) {
  const reference=(data.baselines||[]).find(a=>a.id===line.dataset.reference);
  if(!reference)return;
  if(activeReference&&activeReference!==line)activeReference.removeAttribute('aria-describedby');
  activeReference=line;
  const tooltip=$('base-reference-tooltip'),metrics=summarize(commonClaims(reference));
  tooltip.innerHTML=columns.filter(c=>metrics[c.key].count).map(c=>`<div><span>${esc(c.label)}</span><strong>${fmt(metrics[c.key].value)}${c.unit==='%'?'%':''}</strong></div>`).join('');
  tooltip.hidden=false;line.setAttribute('aria-describedby',tooltip.id);
  const rect=line.getBoundingClientRect();
  tooltip.style.left=`${Math.max(8,Math.min(rect.left,innerWidth-tooltip.offsetWidth-8))}px`;
  const below=rect.bottom+6;
  tooltip.style.top=`${below+tooltip.offsetHeight<innerHeight-8?below:Math.max(8,rect.top-tooltip.offsetHeight-6)}px`;
}
function referenceLine(a) {
  const base=a.base_models[0],org=base.split('/')[0],h=a.harnesses[0],identity=identities.harnesses[h];
  return `<div class="baseline-line" tabindex="0" role="group" data-reference="${esc(a.id)}" aria-label="Base model ${esc(base)} with ${esc(identity?.label||h)}"><a class="baseline-model" href="${safeUrl(a.url)}" target="_blank" rel="noopener">${avatar(identities.profiles[org],org)}<span>${esc(base.split('/').pop())}</span></a><span class="baseline-divider">/</span><span class="baseline-harness">${avatar(identity,identity?.label||h)}<span>${esc(identity?.label||h)}</span></span><span class="baseline-rule" aria-hidden="true"></span></div>`;
}
function render() {
  hideReferenceScores();
  const adapters=scopedEntries().filter(a=>inBase(a)&&(!selectedOrg||families(a).some(base=>base.startsWith(selectedOrg+'/')))&&(!selectedHarness||harnessesFor(a).includes(selectedHarness)));
  const claims=adapters.flatMap(adapter=>commonClaims(adapter).map(c=>({...c,adapter})));
    const byAdapter = new Map();
    for (const c of claims) { if (!byAdapter.has(c.adapter.id)) byAdapter.set(c.adapter.id, []); byAdapter.get(c.adapter.id).push(c); }
    visible = [...byAdapter.values()].map(cs => ({adapter:cs[0].adapter, metrics:summarize(cs)})).filter(item => columns.some(c => item.metrics[c.key].count));
    const column = columns.find(c => c.key === $('metric').value) || columns[0];
    const primary=['avg@3','pass@3','pass@1','tool_calls','output_tokens'];
    const displayColumns = columns.filter(c => c.key === column.key || (primary.includes(c.key) && visible.some(item => item.metrics[c.key].count)));
    const valueOf = item => item.metrics[column.key].value;
    visible.sort((a,b) => (valueOf(a) === null) - (valueOf(b) === null) || (valueOf(a) !== null && valueOf(b) !== null ? (column.direction === 'lower' ? valueOf(a)-valueOf(b) : valueOf(b)-valueOf(a)) : 0) || a.adapter.id.localeCompare(b.adapter.id));
    const baseCount=visible.filter(item=>item.adapter.is_baseline).length;
    $('count').textContent = `${visible.length-baseCount} adapters · ${baseCount} base references`;
    $('table-head').innerHTML = `<tr><th>Rank</th><th>Model</th><th>Base model</th><th>Harness</th>${displayColumns.map(c => `<th data-metric="${esc(c.key)}" title="${esc(c.key === 'pass^3' ? 'Solved in all 3 runs; distinct from pass@3' : c.label)}">${esc(c.label)}${isEfficiency(c.key) ? '<small>100% = base · lower is better</small>' : ''}</th>`).join('')}</tr>`;
    const groups=[];
    for(const item of visible) {
      if(item.adapter.is_baseline) {
        if(!groups.at(-1)?.references)groups.push({references:[]});
        groups.at(-1).references.push(item.adapter);
      } else groups.push(item);
    }
    $('rows').innerHTML = groups.map(item => {
      if(item.references)return `<tr class="baseline-row"><td colspan="${4+displayColumns.length}"><div class="baseline-stack">${item.references.map(referenceLine).join('')}</div></td></tr>`;
      const value = valueOf(item);
      const rank = value === null ? '—' : 1 + visible.filter(other => !other.adapter.is_baseline && valueOf(other) !== null && (column.direction === 'lower' ? valueOf(other) < value : valueOf(other) > value)).length;
      return `<tr><td>${rank}</td><td>${modelCell(item.adapter)}</td><td>${baseCell(item.adapter)}</td><td>${harnessCell(item.adapter)}</td>${displayColumns.map(c => {
        const metric = item.metrics[c.key];
        return `<td data-metric="${esc(c.key)}">${metric.count ? `<a class="metric-cell" href="${safeUrl(item.adapter.url)}" target="_blank" rel="noopener" title="${metric.count} reports; range ${fmt(metric.min)}–${fmt(metric.max)} ${c.unit}"><span class="score">${fmt(metric.value)}${c.unit === '%' ? '%' : ''}</span><small>${metric.count} ${metric.count === 1 ? 'report' : 'reports'}</small></a>` : missingCell(item.adapter,metric,c.key)}</td>`;
      }).join('')}</tr>`;
    }).join('');
  $('empty').hidden = visible.length > 0;
  $('empty').textContent = 'No supported reports match these filters.';
}
$('rows').addEventListener('pointerover',event=>{const line=event.target.closest('.baseline-line');if(line)showReferenceScores(line);});
$('rows').addEventListener('pointerout',event=>{const line=event.target.closest('.baseline-line');if(line&&!line.contains(event.relatedTarget)&&!line.contains(document.activeElement))hideReferenceScores();});
$('rows').addEventListener('focusin',event=>{const line=event.target.closest('.baseline-line');if(line)showReferenceScores(line);});
$('rows').addEventListener('focusout',event=>{const line=event.target.closest('.baseline-line');if(line&&!line.contains(event.relatedTarget))hideReferenceScores();});
$('rows').addEventListener('keydown',event=>{if(event.key==='Escape')hideReferenceScores();});
window.addEventListener('scroll',hideReferenceScores,true);
window.addEventListener('resize',hideReferenceScores);
$('base-options').addEventListener('click',event=>{
  const button=event.target.closest('button');if(!button)return;
  selectedBase=button.dataset.base||'';selectedOrg=button.dataset.org||'';
  $('base-filter').open=false;renderFilters();render();$('base-summary').focus();
});
$('harness-options').addEventListener('click',event=>{
  const button=event.target.closest('button[data-harness]');if(!button)return;
  selectedHarness=button.dataset.harness;$('harness-filter').open=false;renderFilters();render();$('harness-summary').focus();
});
for(const id of ['base-filter','harness-filter']) {
  $(id).addEventListener('toggle',()=>{if($(id).open)$(id==='base-filter'?'harness-filter':'base-filter').open=false;});
  $(id).addEventListener('keydown',event=>{if(event.key==='Escape'){$(id).open=false;$(id).querySelector('summary').focus();}});
}
document.addEventListener('click',event=>{for(const id of ['base-filter','harness-filter'])if(!$(id).contains(event.target))$(id).open=false;});
$('metric').innerHTML=columns.map(c=>`<option value="${esc(c.key)}">${esc(c.label)}</option>`).join('');
$('metric').addEventListener('change',render);
const parseSnapshot=response=>{
  if(!response.ok)throw new Error(`HTTP ${response.status}`);
  return response.json().then(snapshot=>{if(!Array.isArray(snapshot.adapters)||snapshot.adapters.some(a=>!a.id||!Array.isArray(a.claims)))throw new Error('Invalid snapshot');return snapshot;});
};
Promise.all([
  fetch('https://huggingface.co/datasets/harness-hub/harness-adapters-radar/resolve/main/snapshot.json',{cache:'no-store'}).then(parseSnapshot).catch(()=>fetch('data/radar.json').then(parseSnapshot)),
  fetch('assets/identities.json').then(r=>r.ok?r.json():identities).catch(()=>identities)
]).then(([result,assets])=>{
  data=result; identities=assets;
  renderFilters();render();
}).catch(error=>{ $('count').textContent='Snapshot unavailable'; $('empty').hidden=false; $('empty').textContent=`Could not load data (${error.message}).`; });
