(() => {
"use strict";
const $ = (id) => document.getElementById(id);
const data = JSON.parse($("snapshot").textContent);
const escapeHTML = (s) => String(s ?? "").replace(/[&<>"']/g, c =>
  ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"}[c]));
const icon = name => `<svg class="icon" aria-hidden="true"><use href="#${name}"/></svg>`;
const link = (url, label, cls="link") => url
  ? `<a class="${cls}" href="${escapeHTML(url)}" target="_blank" rel="noopener noreferrer">${escapeHTML(label)}${icon("out")}</a>`
  : "";
const number = v => typeof v === "number" && Number.isFinite(v);
const currency = (v, digits=2) => number(v) ? v.toLocaleString("en-US",{
  style:"currency", currency:"USD", minimumFractionDigits:digits, maximumFractionDigits:digits
}) : "—";
const cost = v => number(v) && v > 0 && v < 0.0001 ? "<$0.0001" : currency(v,4);
const percent = n => n === null ? "—" : `${+(n*100).toFixed(1)}%`;
const count = (n, singular, plural=singular+"s") => `${n} ${n===1 ? singular : plural}`;
const unique = values => Array.from(new Set(values));
const byId = list => new Map(list.map(v => [v.id,v]));
const {seeds,cells,generation,environments,evaluation} = data;
const taskMap = byId(seeds), cellMap = byId(cells), envMap = byId(environments);
const stages = ["generation","environments","evaluation"];
const headings = {generation:"Generation", environments:"Environment", evaluation:"Evaluation"};
const groups = unique(cells.map(c=>c.harness)).map(name=>({name, cells:cells.filter(c=>c.harness===name)}));
const orderedCells = groups.flatMap(g=>g.cells);
const original = new Map(environments.filter(r=>!r.cell).map(r=>[r.seed,r]));
const harness = h => ({pi:"Pi",opencode:"OpenCode"})[String(h).toLowerCase()] || h || "—";
const model = c => (c?.model || "—").split("/").pop();
const shortModel = c => {
  const name = model(c);
  if (/^inkling[- ]2[- ]mini/i.test(name)) return "Inkling 2 Mini";
  if (/^qwen4[- ]35b/i.test(name)) return "Qwen4 35B";
  if (/^glm[- ]5\.3[- ]flash/i.test(name)) return "GLM 5.3 Flash";
  return name;
};
const label = c => c ? harness(c.harness)+" · "+shortModel(c) : "Original";
const taskName = seed => taskMap.get(seed)?.title || seed || "Unknown task";
const settings = {stage:"evaluation", origin:"all", tab:"evaluation", page:0, originFilter:"all", env:null};
const PAGE = 9;
const status = r => ["pending","running","done","failed","skipped"].includes(r?.status) ? r.status : "pending";
const graded = r => status(r)==="done" && (r.reward===0 || r.reward===1);
const isDerived = env => Boolean(env?.cell);
const reference = env => env?.provenance==="reference_continuation";
const fromOrigin = (env, origin) => origin==="all" || (env && (
  origin==="derived" ? isDerived(env) : origin==="original" ? !isDerived(env) :
  origin.startsWith("producer/") ? env.cell===origin.slice(9) : origin===env.provenance
));
const originLabels={original:"Original only",derived:"All derived",agent_repair:"Agent repairs",reference_continuation:"Reference continuations"};
const fingerprint = (row, stage) => {
  const env = stage==="evaluation" ? envMap.get(row.env) : stage==="environments" ? row : original.get(row.seed);
  return env?.fingerprint || original.get(row.seed)?.fingerprint || "seed:"+row.seed;
};
const counts = new Map();
for (const env of environments) {
  if(status(env)!=="done" || !env.fingerprint) continue;
  counts.set(env.fingerprint, (counts.get(env.fingerprint)||0)+1);
}
function summarize(rows, stage) {
  const buckets = new Map();
  let pass=0, n=0, active=0, errors=0, skipped=0, pending=0;
  for (const r of rows) {
    if (graded(r)) {
      const fp = fingerprint(r,stage);
      const b = buckets.get(fp) || {correct:0,n:0};
      b.correct += r.reward; b.n++;
      pass+=r.reward; n++;
      buckets.set(fp,b);
    } else if(status(r)==="running") active++;
    else if(status(r)==="failed") errors++;
    else if(status(r)==="skipped") skipped++;
    else pending++;
  }
  let sum = 0;
  for (const b of buckets.values()) sum+=b.correct/b.n;
  return {pass,n,active,errors,skipped,pending,k:buckets.size,rate:buckets.size?sum/buckets.size:null};
}
const chip = (txt,kind) => `<span class="chip ${kind}"><i></i>${escapeHTML(txt)}</span>`;
function stateChip(row,stage) {
  if(status(row)==="done"){
    if(stage==="environments") return chip("Verified","success");
    if(!graded(row)) return chip("Ungraded","empty");
    return row.reward ? chip("Passed","success") : chip("Unsolved","miss");
  }
  switch(status(row)){
    case "failed": return chip("Error","failed");
    case "skipped": return chip(stage==="environments"?"Rejected":"Skipped","empty");
    case "running": return chip("Running","active");
    default: return chip("Pending","empty");
  }
}
function overview() {
  const date = new Date(data.updated_at || "");
  const taskCount = count(seeds.length,"task");
  const models = count(unique(cells.map(c=>c.model)).length,"model");
  $("scope").textContent=[taskCount,models,count(groups.length,"harness","harnesses")].join("  ·  ");
  $("updated").textContent = isNaN(date) ? "Snapshot time unavailable" : "Updated "+date.toLocaleString("en-GB",{
    day:"numeric",month:"short",year:"numeric",hour:"2-digit",minute:"2-digit",timeZone:"UTC"})+" UTC";
  if(!isNaN(date)) $("updated").dateTime=date.toISOString();
  $("source-link").innerHTML=link(data.source_url,"Source dataset","btn");
  $("pilot").innerHTML=link(data.report_url,"Full offline report","reference")+link(data.tasks_url,"All Harbor tasks","reference")+link(data.method_url,"Method & pilot","reference");
  const all=stages.flatMap(s=>data[s]);
  const left=all.filter(r=>["pending","running"].includes(status(r))).length;
  const anyErrors=all.some(r=>status(r)==="failed");
  $("phase").innerHTML=!all.length || all.every(r=>status(r)==="pending") ? chip("Awaiting runs","empty")
    : left ? chip("In progress","active") : anyErrors ? chip("Finished with errors","failed") : chip("Complete","success");
  const slices=(entries,total) => `<div class="track" aria-hidden="true">${entries.map(([v,k])=>
    `<i class="${k}" style="width:${total?Math.max(0,Math.min(100,100*v/total)):0}%"></i>`).join("")}</div>`;
  const metric=(heading,ic,value,outOf,track,description)=>`<div class="metric">
    <div class="metric-label">${icon(ic)}${heading}</div>
    <div class="metric-value">${value}<span>${outOf}</span></div>
    ${track}<div class="subnote">${description}</div></div>`;
  const stageMetric=(stage,title,ic)=>{
    const rows=data[stage], n=rows.length;
    const eligible=stage==="environments" ? r=>status(r)==="done" : graded;
    const done=rows.filter(eligible).length;
    const totals=k=>rows.filter(r=>status(r)===k).length;
    const failed=totals("failed"), running=totals("running"), skipped=totals("skipped");
    const pending=n-failed-running-skipped-done;
    const parts=[];
    if(running) parts.push(`${running} running`);
    if(pending) parts.push(`${pending} pending`);
    if(failed) parts.push(count(failed,"error"));
    if(skipped) parts.push(`${skipped} ${stage==="environments"?"rejected":"skipped"}`);
    if(stage==="environments" && done) {
      parts.unshift(count(counts.size,"distinct starter"));
      const refs=rows.filter(r=>eligible(r)&&reference(r)).length;
      if(refs) parts.push(count(refs,"reference continuation"));
    }
    if(!parts.length) parts.push(n ? "Complete" : "No runs scheduled");
    const track=slices([[done,"done"],[running,"running"],[failed,"failed"],[skipped,"skipped"]],n);
    return metric(title,ic,done,"/ "+n,track,parts.join(" · "));
  };
  const {spent_usd:spent,reserved_usd:reserved,budget_usd:cap}=data;
  const remaining=number(cap)&&number(spent)?cap-spent-(reserved||0):null;
  const budgetText=number(remaining)?`${currency(Math.abs(remaining))} ${remaining>=0?"available":"over budget"}`:"No limit provided";
  const budget=metric("Inference spend","coin",currency(spent,spent>0&&spent<.01?4:2),
    number(cap)?"/ "+currency(cap,cap%1?2:0):"",
    slices([[spent||0,"done"],[reserved||0,"reserved"]],cap),
    (reserved?`${currency(reserved)} reserved · `:"")+budgetText);
  $("summary").innerHTML=stageMetric("generation","Agent runs","trace")+
    stageMetric("environments","Verified environments","box")+
    stageMetric("evaluation","Graded runs","grade")+budget;
}
function heat(rate) {
  if(rate===null) return "none";
  if(rate===1) return "full";
  if(rate>=.8) return "high";
  if(rate>=.6) return "good";
  if(rate>=.4) return "mid";
  if(rate>0) return "low";
  return "zero";
}
function matrix() {
  const stage=settings.stage;
  const isEval=stage==="evaluation";
  $("origin").disabled=!isEval;
  $("origin").parentElement.hidden=!isEval;
  for (const button of $("stages").querySelectorAll("button")) button.setAttribute("aria-pressed",String(stage===button.dataset.stage));
  const rows=data[stage].filter(r=>!isEval || fromOrigin(envMap.get(r.env),settings.origin));
  const summary=summarize(rows,stage);
  const tasks=[null,...seeds];
  const rowHeading=s=>s?escapeHTML(s.title||s.id):"All tasks";
  const select=(seed,cell)=>`data-task="${escapeHTML(seed?.id)}" data-cell="${escapeHTML(cell?.id)}"`;
  const taskButton=(s,i)=>s?`<button class="task-link" ${select(s,null)} title="${rowHeading(s)}">
      <span class="task-index">${String(i).padStart(2,"0")}</span><span>${rowHeading(s)}</span>${icon("arrow")}</button>`
    :`<button class="task-link all" ${select(null,null)}>All tasks${icon("arrow")}</button>`;
  function tile(s,c) {
    const subset=rows.filter(r=>r.cell===c.id&&(!s||r.seed===s.id));
    const t=summarize(subset,stage);
    const text=t.n ? `${percent(t.rate)} pass rate, ${t.pass} of ${t.n} passed across ${count(t.k,"starter")}`
      : t.active ? "Running" : t.pending ? "Pending" : t.errors ? "Error" : t.skipped ? "Skipped" : "No runs";
    const textAlt=`${s?.title||s?.id||"All tasks"} · ${label(c)} · ${text}`;
    const extra=[t.pending?`${t.pending} pending`:"",t.active?`${t.active} running`:"",t.errors?count(t.errors,"error"):"",t.skipped?`${t.skipped} skipped`:""].filter(Boolean);
    const hint=t.n?`${t.pass}/${t.n}`:text;
    const mark=t.active?'<i class="busy" aria-hidden="true"></i>':"";
    const warning=t.errors?'<i class="warning" aria-hidden="true">!</i>':"";
    const title=escapeHTML([textAlt,...extra].join(" · "));
    return `<button ${select(s,c)} class="tile ${heat(t.rate)}" aria-label="${title}" title="${title}">
      <strong>${percent(t.rate)}</strong><span>${hint}</span>${mark}${warning}</button>`;
  }
  const cellHeader=c=>`<th scope="col"><button ${select(null,c)} title="${escapeHTML(c.model)}">${escapeHTML(shortModel(c))}</button></th>`;
  const table=`<table class="matrix"><caption class="sr">${headings[stage]} pass rates by task, model and harness</caption>
    <colgroup span="1"></colgroup>${groups.map(g=>`<colgroup span="${g.cells.length}"></colgroup>`).join("")}
    <thead><tr><th class="task-col" scope="col" rowspan="2">Repair task</th>
    ${groups.map(g=>`<th scope="colgroup" colspan="${g.cells.length}" class="harness-group">${escapeHTML(harness(g.name))}</th>`).join("")}</tr>
    <tr>${orderedCells.map(cellHeader).join("")}</tr></thead>
    <tbody>${tasks.map((s,i)=>`<tr class="${s?'':'overall'}"><th scope="row">${taskButton(s,i)}</th>
    ${groups.map(g=>g.cells.map((c,j)=>`<td class="${j===0?'group-start':''}">${tile(s,c)}</td>`).join("")).join("")}</tr>`).join("")}
    </tbody></table>`;
  const mobile=`<div class="mobile-matrix">${tasks.map((s,i)=>`<section class="task-card ${s?'':'overall'}">${taskButton(s,i)}
    <div class="mobile-grid" style="--cols:${Math.max(1,...groups.map(g=>g.cells.length))}">
    <span></span>${(groups[0]?.cells||[]).map(c=>`<span title="${escapeHTML(c.model)}">${escapeHTML(shortModel(c))}</span>`).join("")}
    ${groups.map(g=>`<span class="h-label">${escapeHTML(harness(g.name))}</span>${g.cells.map(c=>tile(s,c)).join("")}`).join("")}
    </div></section>`).join("")}</div>`;
  $("matrix").innerHTML=cells.length&&seeds.length ? table+mobile : '<p class="blank">The matrix will appear when tasks and models are available.</p>';
  $("explain").textContent=summary.n ? `${count(summary.k,"starter")} · ${summary.n} graded. Each starter has equal weight. Fractions show passes over attempts.`
    : "No grades yet. Select a cell to inspect its runs.";
}
let visible=[];
const options=(node, choices, value="")=>{
  node.replaceChildren(...choices.map(([id,name])=>new Option(name,id)));
  node.value=choices.some(([id])=>id===value)?value:"";
};
function filtersInit(){
  const producers=document.createElement("optgroup");
  producers.label="Source agent";
  for(const cell of orderedCells) {
    const key="producer/"+cell.id;
    originLabels[key]="Source · "+label(cell);
    producers.appendChild(new Option(originLabels[key],key));
  }
  $("origin").appendChild(producers);
  options($("task-filter"),[["","All tasks"],...seeds.map(s=>[s.id,s.title||s.id])]);
  options($("cell-filter"),[["","All models"],...orderedCells.map(c=>[c.id,label(c)])]);
}
function renderStatusFilter(){
  const envs=settings.tab==="environments";
  options($("status-filter"),[["","All statuses"],["running","Running"],["pending","Pending"],
    ...(envs?[["done","Verified"]]:[["done","Graded"],["pass","Passed"],["miss","Unsolved"]]),
    ["failed","Error"],["skipped",envs?"Rejected":"Skipped"]],$("status-filter").value);
}
const matchesStatus=(row,filter)=>{
  if(!filter) return true;
  if(filter==="pass"||filter==="miss") return graded(row) && row.reward===(filter==="pass"?1:0);
  if(filter==="done"&&settings.tab!=="environments") return graded(row);
  return status(row)===filter;
};
const relatedEnv=(r,s)=>s==="evaluation"?envMap.get(r.env):s==="environments"?r:null;
const tag=env=>!env?"":reference(env)?'<span class="tag derived">Reference</span>':isDerived(env)?'<span class="tag derived">Derived</span>':'<span class="tag">Original</span>';
const starterLabel=e=> {
  if(!e) return "";
  if(!isDerived(e)) return "Original";
  return (reference(e)?"Reference · ":"Derived · ")+label(cellMap.get(e.cell));
};
const duplicate=env=>env?.fingerprint && counts.get(env.fingerprint)>1;
const contextButton=(text,key)=>`<button class="context-item" data-clear="${key}">${escapeHTML(text)}${icon("close")}</button>`;
function renderRuns(){
  const stage=settings.tab;
  for (const b of $("tabs").querySelectorAll("button")){
    b.setAttribute("aria-pressed",String(b.dataset.tab===stage));
  }
  const query=$("query").value.trim().toLowerCase(),seed=$("task-filter").value,cell=$("cell-filter").value;
  const wanted=$("status-filter").value,origin=settings.originFilter;
  const match = r=>{
    if((seed&&r.seed!==seed)||(cell&&r.cell!==cell)||!matchesStatus(r,wanted)) return false;
    const env=relatedEnv(r,stage);
    if(stage!=="generation"&&(!fromOrigin(env,origin)||(settings.env && env?.id!==settings.env))) return false;
    if(!query) return true;
    const c=cellMap.get(r.cell);
    return [r.id,taskName(r.seed),r.cell,r.seed,c?.model,label(c),env?.id,starterLabel(env),env?.fingerprint,
      r.reason,r.status,r.termination,env?.provenance,r.rate_limits?"rate limit":"",r.missing_paths?"missing path":"",r.attempt>1?"retry interrupted":""].join(" ").toLowerCase().includes(query);
  };
  const order={running:0,failed:1,done:2,skipped:3,pending:4};
  visible=data[stage].filter(match).sort((a,b)=>order[status(a)]-order[status(b)]);
  const n=visible.length;
  const chips=[];
  if(stage!=="generation"&&origin!=="all") chips.push(contextButton(originLabels[origin],"origin"));
  if(stage!=="generation"&&settings.env) chips.push(contextButton("Environment "+settings.env,"env"));
  $("context").hidden=!chips.length;
  $("context").innerHTML=chips.join("");
  $("clear").disabled=!(query||seed||cell||wanted||chips.length);
  $("result-count").textContent=n===data[stage].length?String(n):`${n} of ${data[stage].length}`;
  $("export").disabled=!n;
  settings.page=Math.min(settings.page,Math.max(0,Math.ceil(n/PAGE)-1));
  const start=settings.page*PAGE;
  const end=Math.min(start+PAGE,n);
  $("prev").disabled=start<=0;
  $("next").disabled=end>=n;
  $("range").textContent=n?`${start+1}–${end} of ${n}`:"No matching rows";
  const verify=stage==="environments";
  const cols=["Task",verify?"Generated by":"Harness and model",verify?"Starter":stage==="generation"?"Origin":"Environment","Outcome",verify?"Copies":"Cost",""];
  const header=cols.map(name=>`<th scope="col">${escapeHTML(name)}</th>`).join("");
  const rows=visible.slice(start,end).map((r,i)=>{
    const env=relatedEnv(r,stage),c=cellMap.get(r.cell);
    const copy=verify&&r.fingerprint&&status(r)==="done"?counts.get(r.fingerprint):null;
    const caption=verify?(r.fingerprint?.slice(0,10)||"—"):stage==="generation"?"Original":starterLabel(env);
    const title=escapeHTML(taskName(r.seed));
    const labelText=escapeHTML(label(c));
    const failure=r.reason?`<small class="reason" title="${escapeHTML(r.reason)}">${escapeHTML(r.reason)}</small>`:"";
    const opener=escapeHTML(`Inspect ${headings[stage].toLowerCase()} · ${taskName(r.seed)} · ${label(c)} · ${r.id}`);
    return `<tr data-idx="${i+start}">
      <td class="row-task"><button class="open-row" aria-label="${opener}"><span>${title}</span>${icon("arrow")}</button></td>
      <td class="row-model">${labelText}</td>
      <td class="row-origin">${verify?`${tag(env)} <code>${escapeHTML(caption)}</code>`:`${escapeHTML(caption)}`}</td>
      <td class="row-state">${stateChip(r,stage)}${failure}</td>
      <td class="row-amount">${verify?(copy?count(copy,"copy","copies"):"—"):cost(r.cost_usd)}</td>
      <td class="row-go">${icon("arrow")}</td></tr>`;
  }).join("");
  $("registry").innerHTML=n?`<table class="records"><caption class="sr">Filtered ${headings[stage].toLowerCase()} records</caption>
    <thead><tr>${header}</tr></thead><tbody>${rows}</tbody></table>`:
    '<p class="blank">No matching records. Try a different filter.</p>';
}
function reset(){
  for(const id of ["task-filter","cell-filter","query","status-filter"]) $(id).value="";
  Object.assign(settings,{page:0,originFilter:"all",env:null});
}
function chooseTab(tab) {
  settings.tab=tab;
  settings.page=0;
  renderStatusFilter();
  renderRuns();
}
function jumpToRuns(tab,task="",cell="",origin="all",env=null){
  reset();
  $("task-filter").value=task;
  $("cell-filter").value=cell;
  settings.originFilter=origin;settings.env=env;
  chooseTab(tab);
  $("run-title").focus({preventScroll:true});
  $("runs").scrollIntoView({block:"start"});
}
function popup(title,html) {
  $("detail-title").textContent=title;
  $("dialog-content").innerHTML=html;
  $("detail").showModal();
  $("detail").scrollTop=0;
}
const field=(k,v)=>`<div><dt>${escapeHTML(k)}</dt><dd>${v}</dd></div>`;
const fieldText=(k,v)=>field(k,escapeHTML(v));
const code=(k,v)=>field(k,`<code>${escapeHTML(v)}</code>`);
function inspect(row,stage){
  const seed=taskMap.get(row.seed),c=cellMap.get(row.cell),env=relatedEnv(row,stage);
  const convert=stage==="environments";
  const trace=convert?generation.find(r=>r.cell===row.cell&&r.seed===row.seed):row;
  const producer=cellMap.get(env?.cell);
  const start=number(env?.before)&&number(env?.total)?env:seed;
  const seedStats=number(start?.before)&&number(start?.total)?fieldText("Starter tests",`${start.before} of ${start.total} passed before repair`):"";
  const countsText=duplicate(env)?`<p class="detail-note">${counts.get(env.fingerprint)} verified environments share this starter. The overall score gives their mean the same weight as one other starter.</p>`:"";
  const refs=[
    link(trace?.url,"Run trace","btn"),
    link(trace?.interruption_url,"Interrupted attempts","btn"),
    link(env?.continuation_url,"Reference continuation","btn"),
    link(env?.rejection_url,"Direct conversion","btn"),
    link(row.verifier_url,"Verifier result","btn"),
    link(env?.url,"Environment","btn"),
    link(!convert&&env?.verifier_url&&env.verifier_url!==row.verifier_url?env.verifier_url:null,"Build checks","btn"),
    link(seed?.url,"Source trajectory","btn"),
  ].filter(Boolean);
  const envBtn=env&&stage==="environments"?'<button class="btn deep" id="eval-jump">Show evaluations</button>':"";
  const sourceBtn='<button class="btn" id="env-jump">Task environments</button>';
  popup(headings[stage]+" details",`
    <div class="detail-top">${stateChip(row,stage)}${tag(env)}</div>
    <h3>${escapeHTML(taskName(row.seed))}</h3>
    <dl>${code("ID",row.id)}
    ${c?fieldText("Harness",harness(c.harness))+fieldText("Model",c.model):fieldText("Source","Original trajectory")}
    ${seedStats}
    ${row.termination?fieldText("Run ended",row.termination.replaceAll("_"," ")):""}
    ${number(row.f2p_passed)&&number(row.f2p_total)?fieldText("Failing tests fixed",row.f2p_passed+" of "+row.f2p_total):""}
    ${number(row.p2p_passed)&&number(row.p2p_total)?fieldText("Passes retained",row.p2p_passed+" of "+row.p2p_total):""}
    ${number(row.tool_calls)?fieldText("Tool calls",row.tool_calls):""}
    ${number(row.source_writes)?fieldText("Source writes",row.source_writes):""}
    ${number(row.rejected_actions)?fieldText("Rejected actions",row.rejected_actions):""}
    ${row.missing_paths?fieldText("Missing path",row.missing_paths+" of "+row.rejected_actions+" rejected actions"):""}
    ${number(row.requests)?fieldText("Provider requests",row.requests):""}
    ${row.attempt>1?fieldText("Attempt",row.attempt):""}
    ${row.attempt>1&&number(row.attempt_requests)?fieldText("Graded requests",row.attempt_requests):""}
    ${row.rate_limits?fieldText("Rate limits",row.rate_limits+" of "+row.requests+" requests"):""}
    ${row.provider_errors?fieldText("Provider errors",row.provider_errors):""}
    ${number(row.prompt_tokens)&&number(row.completion_tokens)?fieldText("Tokens",row.prompt_tokens.toLocaleString("en-US")+" in · "+row.completion_tokens.toLocaleString("en-US")+" out"):""}
    ${graded(row)?fieldText("Reward",row.reward):""}
    ${number(row.cost_usd)?fieldText("Cost",cost(row.cost_usd)):""}
    ${!convert&&row.env?code("Environment",row.env):""}
    ${!convert&&producer?fieldText("Generated by",label(producer)):""}
    ${env?.fingerprint?code("Starter fingerprint",env.fingerprint):""}</dl>
    ${row.reason?`<h4>Run note</h4><p class="run-note">${escapeHTML(row.reason)}</p>`:""}
    ${reference(env)?'<p class="detail-note">The agent left a failing submission. This environment starts at those files. A separate reference repair supplies a passing control. The original run keeps its zero score.</p>':""}
    ${row.attempt>1?'<p class="detail-note">A provider interruption ended an earlier attempt without a grade. Usage includes all attempts. The verdict and tool counts refer to the graded attempt.</p>':""}
    ${countsText}
    ${refs.length?`<h4>Artifacts</h4><div class="links">${refs.join("")}</div>`:""}
    <div class="related">${sourceBtn}${envBtn}</div>`);
  $("env-jump").onclick=()=>{$("detail").close();jumpToRuns("environments",row.seed);};
  if($("eval-jump")) $("eval-jump").onclick=()=>{$("detail").close();jumpToRuns("evaluation",row.seed,"","all",row.id);};
}
function method(){
  const before=seeds.filter(r=>number(r.before)&&number(r.total));
  const digits=before.reduce((a,r)=>[a[0]+r.before,a[1]+r.total],[0,0]);
  popup("How to read the matrix",`
    <div class="method">
     <h3>One vote per starter</h3>
     <p>For each model and harness, a score averages the pass rates of distinct starting projects. Repeated environments with the same fingerprint share one vote. If a fingerprint is missing, the report groups by source task.</p>
     <p>Fractions count successful attempts over all graded attempts. The percentage can differ from the fraction when some starters have more runs than others. A dash means no grade is available.</p>
     <h3>Three stages</h3>
     <p><b>Generation.</b> An agent attempts each original repair. Each attempt can produce a new trace.</p>
     <p><b>Verification.</b> The build pipeline checks the original and derived traces. A rejected trace has no accepted environment. Each copy count includes the current environment. A reference continuation uses the final failing submission as its starter and the pinned reference repair as its passing control. The failed agent attempt still scores zero.</p>
     <p><b>Evaluation.</b> Each model and harness attempts the verified environments afresh. Use the source agent filter to compare all six solvers on environments made from one agent’s traces. A passing repair earns 1. An unsolved repair earns 0. Pending, skipped and errored attempts have no grade.</p>
     ${before.length?`<p>Across ${count(before.length,"source task")}, the recorded starters passed ${digits[0]} of ${digits[1]} tests. These test counts describe the starting point and never enter the pass rates.</p>`:""}
     <p>Search for “missing path” to find episodes where a read, edit or write omitted its required path. “Rate limit” selects attempts with provider HTTP 429 responses.</p>
     <h3>Inference cost</h3>
     <p>The reported total includes provider checks, calibration and all matrix requests. The controller reserves the maximum possible cost of each outstanding call.</p>
     ${data.unreported_usd?'<p>Of the reserved amount, '+currency(data.unreported_usd,4)+' covers requests without usage reports. This is an upper bound on additional spend.</p>':""}
     ${link(data.usage_url,"Provider usage CSV","btn")}
     <h3>Models</h3><ul>${unique(cells.map(c=>c.model)).map(m=>`<li><code>${escapeHTML(m)}</code></li>`).join("")}</ul>
     <p>The six calibration runs are reported separately under Method &amp; pilot. They do not enter the pass rates.</p>
     <p>This page shows a snapshot in UTC. Reload it to check for a newer version.</p>
     ${data.audit_url?'<div class="links">'+link(data.audit_url,"Audit record","btn")+link(data.report_url,"Download all evidence","btn")+'</div>':""}
    </div>`);
}
function exportCSV(){
  const columns=["id","seed","title","cell","harness","model","env","origin","fingerprint","status","reward","cost_usd","reason","termination","attempt","attempt_requests","interruption_url","tool_calls","source_writes","rejected_actions","missing_paths","requests","provider_responses","rate_limits","provider_errors","prompt_tokens","completion_tokens","cached_tokens","f2p_passed","f2p_total","p2p_passed","p2p_total","provenance","url","verifier_url","continuation_url"];
  function csv(value) {
    let s=String(value??"");
    if(/^\s*[=+@-]/.test(s)) s="'"+s;
    return '"'+s.replace(/"/g,'""')+'"';
  }
  const lines=[columns.join(",")];
  for(const r of visible) {
    const c=cellMap.get(r.cell),env=relatedEnv(r,settings.tab);
    const row={...r,status:status(r),title:taskName(r.seed),harness:c?.harness,model:c?.model,env:env?.id,
      origin:isDerived(env)?"derived":"original",provenance:env?.provenance,continuation_url:env?.continuation_url,fingerprint:env?.fingerprint,reward:graded(r)?r.reward:null};
    lines.push(columns.map(k=>csv(row[k])).join(","));
  }
  const a=document.createElement("a");
  const blob=new Blob(["\uFEFF"+lines.join("\r\n")],{type:"text/csv;charset=utf-8"});
  a.href=URL.createObjectURL(blob);a.download="atlas-"+settings.tab+".csv";a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}
$("method").onclick=method;$("weights").onclick=method;
$("dismiss").onclick=()=>$("detail").close();
$("detail").addEventListener("click",event=>{
  if(event.target!==$("detail"))return;
  const b=$("detail").getBoundingClientRect();
  if(event.clientX<b.left||event.clientX>b.right||event.clientY<b.top||event.clientY>b.bottom) $("detail").close();
});
$("stages").onclick=e=>{const b=e.target.closest("button");if(b){settings.stage=b.dataset.stage;matrix();}};
$("origin").onchange=e=>{settings.origin=e.target.value;matrix();};
$("matrix").onclick=e=>{
  const b=e.target.closest("[data-task]");
  if(b)jumpToRuns(settings.stage,b.dataset.task,b.dataset.cell,settings.stage==="evaluation"?settings.origin:"all");
};
$("tabs").onclick=e=>{
  const b=e.target.closest("button");
  if(!b) return;
  const tab=b.dataset.tab;
  // A solver filter is not a producer filter, even if the model names match.
  if((tab==="evaluation")!==(settings.tab==="evaluation")) $("cell-filter").value="";
  if(tab==="generation"){settings.originFilter="all";settings.env=null;}
  if(tab!==settings.tab) $("status-filter").value="";
  chooseTab(tab);
};
for(const id of ["task-filter","cell-filter","status-filter","query"]){
  $(id).addEventListener(id==="query"?"input":"change",()=>{
    settings.page=0;
    if(id==="task-filter") settings.env=null;
    renderRuns();
  });
}
$("context").onclick=e=>{
  const b=e.target.closest("button");
  if(!b)return;
  if(b.dataset.clear==="env")settings.env=null;else settings.originFilter="all";
  settings.page=0;renderRuns();
};
$("clear").onclick=()=>{reset();renderRuns();};
$("registry").onclick=e=>{
  const row=e.target.closest("[data-idx]");
  if(row)inspect(visible[Number(row.dataset.idx)],settings.tab);
};
for(const id of ["prev","next"]) $(id).onclick=()=>{
  settings.page+=id==="next"?1:-1;
  renderRuns();
  $("runs").scrollIntoView({block:"start"});
};
$("export").onclick=exportCSV;
const evaluationStarted=evaluation.some(r=>["done","running","failed"].includes(status(r)));
const generationStarted=generation.some(r=>status(r)!=="pending");
if (!evaluationStarted && generationStarted) settings.stage="generation";
overview();
filtersInit();
matrix();
chooseTab(evaluationStarted?"evaluation":generationStarted?"generation":"environments");
})();
