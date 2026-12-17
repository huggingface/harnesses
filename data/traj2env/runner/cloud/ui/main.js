(() => {
"use strict";
const d=JSON.parse(document.getElementById("evo-data").textContent);
const assets=document.getElementById("evo-template"), host=document.getElementById("evo");
const root=host.attachShadow({mode:"open"});
root.append(assets.content.cloneNode(true));
const $=id=>root.getElementById(id);
const esc=value=>String(value??"").replace(/[&<>"']/g,ch=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[ch]));
const link=(href,label)=>'<a href="'+esc(href)+'" target="_blank" rel="noopener noreferrer">'+esc(label)+'</a>';
const a=d.audit, cells=Object.keys(d.names), rows=d.trials, variants=d.variants, ranks=d.baseline.ranked.slice(0,3);
const short={inkling:"Ink",qwen:"Qwen",glm:"GLM"};
const label={queue:"Queue",catalog:"Catalog",telemetry:"Telemetry"};
const total=(xs,f)=>xs.reduce((v,x)=>v+Number(f(x)),0);
const format=(m,n)=>n?m+"/"+n:"·";
const pct=(m,n)=>n?(m/n*100).toFixed(1)+"%":"Pending";
const cost=n=>"USD "+Number(n).toFixed(3);
const ids=[0,1,2,3,4,5,6];
const dataFor=(key,n)=>{
  if(n===0) return [total(ranks,x=>key==="all"?x.passed:x.cell_passes[key]),total(ranks,x=>key==="all"?x.trials:x.environments.length)];
  const subset=rows.filter(x=>(key==="all"||key===x.cell)&&(n===null||x.round===n));
  return [total(subset,x=>x.reward),subset.length];
};
const roundCount=n=>dataFor("all",n);
const stat=(key,value,suffix)=>'<div class="stat"><span class="caps">'+esc(key)+'</span><b>'+esc(value)+'</b><p>'+esc(suffix)+'</p></div>';
const latest=variants.reduce((q,x)=>Math.max(q,x.round),0);
$("metrics").innerHTML=stat("Pass rate",pct(a.passed,a.trials),a.passed+" of "+a.trials+" graded trials")+
  stat("Coverage",a.trials+" / 216",a.rounds+" of 6 rounds complete")+
  stat("Admitted tasks",variants.length+" / 36",a.controls+" controls passed")+
  stat("Provider usage",cost(a.evaluation_cost_usd),"Graded trials and retries");
$("updated").textContent=(a.complete?"Complete":"In progress")+" · "+a.at.slice(0,16).replace("T"," ")+" UTC";
for(const key of cells) $("config").add(new Option(d.names[key],key));
for(let n=latest;n>=1;n--) $("round").add(new Option("Round "+n,String(n)));
function showScores() {
 const key=$("config").value, cap=key==="all"?36:6;
 $("plot").innerHTML=ids.map(n=>{
   const [m,k]=dataFor(key,n), inc=n>0&&k>0&&k<cap, name=n===0?"Start":"R"+n;
   return '<div class="barcell '+(inc?"incomplete":"")+'"><b>'+(k?Math.round(m/k*100)+"%":"·")+'</b><small>'+format(m,k)+'</small><div class="track"><div class="fill" style="height:'+(k?m/k*100:0)+'%"></div></div><strong>'+name+'</strong></div>';
 }).join("");
 const fifth=rows.filter(x=>x.round<=5&&(key==="all"||x.cell===key));
 const note=[];
 if(a.rounds>=5) note.push("Round 5 passed "+format(...dataFor(key,5))+". Rounds 1 to 5 passed "+format(total(fifth,x=>x.reward),fifth.length)+".");
 if(a.rounds===6)note.push("Round 6, the fifth repeat, passed "+format(...dataFor(key,6))+".");
 if(a.rounds<6)note.push("Striped bars show partial rounds. Blank bars have no grades yet.");
 note.push("The starting rate is "+pct(...dataFor(key,0))+" for the selected families.");
 $("trend-note").textContent=note.join(" ");
 $("scores").innerHTML='<thead><tr><th scope="col">Harness and model</th><th>Start</th>'+ids.slice(1).map(n=>"<th>R"+n+"</th>").join("")+'<th>Evolved</th></tr></thead><tbody>'+
 [...cells,"all"].map(c=>'<tr class="'+(c==="all"?"total":c===key?"chosen":"")+'"><td>'+esc(d.names[c]||"All six")+'</td>'+[...ids,null].map(n=>'<td class="'+(n===0?"base":"")+'">'+format(...dataFor(c,n))+'</td>').join("")+'</tr>').join("")+'</tbody>';
}
function badge(r) {
 return r==null?'<span class="pending" aria-label="Pending">·</span>':r?'<span class="yes" aria-label="Pass">✓</span>':'<span class="no" aria-label="Miss">×</span>';
}
function selection(x) {
 const r=d.decisions.find(y=>y.selected===x.id||y.sibling===x.id);
 if(!r)return "";
 const branch=id=>id.split("--ts-")[1].toUpperCase();
 const sides=branch(r.selected)+" and "+branch(r.sibling);
 const checks=format(r.selected_checks_passed,r.selected_checks_total)+" versus "+format(r.other_checks_passed,r.other_checks_total);
 const summary={
  pass_count:branch(r.selected)+" passed "+r.selected_passes+"/6 trials and "+branch(r.sibling)+" passed "+r.other_passes+"/6. The lower pass count decided the selection.",
  check_fraction:sides+" both passed "+r.selected_passes+"/6 trials. The lower fraction of checks passed decided the selection ("+checks+").",
  id_tie:sides+" tied on both pass count ("+r.selected_passes+"/6) and fraction of checks passed ("+checks+"). Task ID settled the tie. These scores leave relative difficulty unresolved."
 };
 return '<p class="selection"><strong>Selected '+esc(branch(r.selected))+'</strong> · '+esc(summary[r.basis])+'</p>';
}
function task(x) {
 const sub=rows.filter(t=>t.variant===x.id);
 const outcomes=cells.map(c=>{
   const t=sub.find(q=>q.cell===c);
   if(!t)return '<tr><td>'+esc(d.names[c])+'</td><td colspan="8">Pending</td></tr>';
   return '<tr><td>'+esc(d.names[c])+'</td><td>'+badge(t.reward)+'</td><td>'+format(t.tests_passed,t.tests_total)+'</td><td>'+(t.public_checks_pass?"Pass":"Miss")+'</td><td>'+(t.verifier_status!=="graded"?"Invalid":t.first_failed_stage===0?"Original":t.first_failed_stage??"None")+'</td><td>'+t.missing_paths+'</td><td>'+esc(t.termination.replaceAll("_"," "))+'</td><td>'+link(d.view+"traces/"+t.id+".json","Trace")+'</td><td>'+link(d.view+"verdicts/"+t.id+".json","Verdict")+'</td></tr>';
 }).join("");
 const result=cells.map(c=>'<span title="'+esc(d.names[c])+'">'+badge(x[c])+'</span>').join("");
 const parent=x.parent.includes("--original")?label[x.family]+" original":label[x.family]+" "+x.parent.split("--ts-")[1].toUpperCase();
 return '<details data-id="'+esc(x.id)+'"><summary class="task"><div><span class="arr"></span><strong>'+label[x.family]+' · '+esc(x.lineage.toUpperCase())+'</strong> '+(x.selected?'<span class="tag">Selected</span>':'')+'<span class="title">'+esc(x.title)+'</span></div>'+result+'<strong>'+format(x.passed,x.trials)+'</strong></summary><div class="details">'+
 '<div class="detail-top"><strong>Parent · '+esc(parent)+'</strong>'+link(d.view+"controls/"+x.id+".json","Review and five controls ↗")+link(d.get+"bundles/"+x.id+".zip","Harbor task ↓")+'</div>'+
 '<h3>'+esc(x.title)+'</h3><p>'+esc(x.summary)+'</p>'+selection(x)+'<p>The reference passed '+format(x.oracle_tests,x.checks)+' checks. The deliberately incomplete repair passed '+format(x.partial_fix_tests,x.checks)+' and earned zero.</p>'+
 '<div class="scrolling" role="region" aria-label="Trials" tabindex="0"><table><thead><tr><th>Solver</th><th>Grade</th><th>Checks</th><th>Public</th><th>First miss</th><th>Missing paths</th><th>End of run</th><th>Trace</th><th>Grade file</th></tr></thead><tbody>'+outcomes+'</tbody></table></div>'+
 '<p style="margin:12px 0 2px">Private starter image</p><code>'+esc(x.image)+'</code></div></details>';
}
function showTasks(){
 const chosen=$("round").value,f=$("family").value;
 const listing=ids.slice(1).reverse().filter(n=>chosen==="all"||Number(chosen)===n);
 const header='<div class="column-headers"><span>Family · branch</span>'+cells.map(c=>'<span title="'+esc(d.names[c])+'"><b>'+(c.startsWith("pi-")?"Pi":"OC")+'</b> '+short[c.split("-")[1]]+'</span>').join("")+'<span>Passed</span></div>';
 $("rows").innerHTML=listing.map(n=>{
  const group=variants.filter(x=>x.round===n&&(f==="all"||x.family===f));
  if(!group.length)return "";
  const passes=total(group,x=>x.passed),graded=total(group,x=>x.trials);
  return '<div class="batch"><div class="sectionbar"><h3>Round '+n+'</h3><p>'+format(passes,graded)+' passed · '+graded+'/'+(f==="all"?36:12)+' graded</p></div>'+header+group.map(task).join("")+'</div>';
 }).join("")||'<p class="note">No admitted tasks match these filters.</p>';
}
$("config").addEventListener("change",showScores);
$("round").addEventListener("change",showTasks);
$("family").addEventListener("change",showTasks);
showScores();showTasks();
function showBreakdown(){
 const selects=["config","round","family"].map($), [solver,round,family]=selects.map(s=>s.value);
 const sample=rows.filter(x=>(solver==="all"||x.cell===solver)&&(round==="all"||x.round===Number(round))&&(family==="all"||x.family===family));
 $("scope").textContent=selects.map(s=>s.selectedOptions[0].textContent).join(" · ")+" · "+sample.length+" graded trials";
 const classes=["pass","original","inherited","newest_only","invalid"];
 const line=(name,group,totalRow=false)=>'<tr'+(totalRow?' class="total"':'')+'><th scope="row">'+esc(name)+'</th>'+
   classes.map(k=>'<td>'+group.filter(x=>x.first_miss_class===k).length+'</td>').join("")+'<td>'+group.length+'</td></tr>';
 const groups=ids.slice(1).map(n=>sample.filter(x=>x.round===n)).filter(group=>group.length);
 $("breakdown").innerHTML='<thead><tr><th scope="col">Round</th><th>Passed</th><th>Original</th><th>Earlier stage</th><th>Newest only</th><th>Invalid</th><th>Graded</th></tr></thead><tbody>'+
   groups.map(group=>line("Round "+group[0].round,group)).join("")+'</tbody><tfoot>'+line("Total",sample,true)+'</tfoot>';
 const misses=sample.filter(x=>!x.reward), recovered=sample.filter(x=>x.reward&&x.missing_paths>0).length;
 function diag(label,pred){return '<div class="diag"><b>'+misses.filter(pred).length+' / '+misses.length+'</b><p>'+esc(label)+'</p></div>'}
 $("diagnostics").innerHTML=misses.length?
  diag("misses had no accepted source writes",x=>x.source_writes===0)+diag("misses ended normally without submitting",x=>x.termination==="finished_without_submit")+
  diag("misses passed all public checks",x=>x.public_checks_pass)+diag("misses passed the original tests",x=>x.original_pass)+diag("misses reached a time, request or action limit",x=>["model_turn_limit","step_limit","timeout"].includes(x.termination))+diag("misses included a missing path",x=>x.missing_paths>0):
  '<p style="grid-column:1/-1">'+(sample.length?"All graded trials in this selection passed.":"No graded trials match these filters.")+'</p>';
 $("path-note").textContent=(misses.length?"The six counts overlap. A zero write count can include rejected edits. ":"")+"A missing file path can cause a read, edit or write to be rejected. Of the trials shown, "+recovered+" passed despite at least one such rejection.";
}
for(const id of ["config","round","family"]) $(id).addEventListener("change",showBreakdown);
showBreakdown();
const ratioFor=group=>group.trials?format(group.passed,group.trials):"·";
$("lengths").innerHTML='<thead><tr><th>Model</th><th>Below 32,768 tokens</th><th>At 32,768 tokens</th><th>Length unknown</th><th>All trials</th></tr></thead><tbody>'+
 Object.entries(d.lengths).map(([name,group])=>'<tr><td>'+esc(name.split("/").pop())+'</td>'+["below_limit","at_limit","missing"].map(k=>'<td>'+ratioFor(group.by_final[k])+'</td>').join("")+'<td>'+ratioFor(group)+'</td></tr>').join("")+'</tbody>';
const atLimit=Object.values(d.lengths).map(group=>group.by_final.at_limit);
$("limit-note").textContent=total(atLimit,x=>x.trials)+" trials reached the 32,768-token cap on their final request. Of these, "+total(atLimit,x=>x.with_source_writes)+" recorded a source write and "+total(atLimit,x=>x.passed)+" passed.";
const perf=d.performance;
const number=v=>v==null?"·":v.toFixed(1);
$("throughput").innerHTML='<thead><tr><th>Round</th><th>Grades / h</th><th>Admissions / h</th><th>Median trial</th><th>Peak solvers</th><th>Peak reviewers</th><th>HTTP 429</th></tr></thead><tbody>'+
 perf.rounds.map(r=>'<tr><td>Round '+r.round+(r.complete?"":" (partial)")+'</td><td>'+number(r.grades_per_hour)+'</td><td>'+number(r.admissions_per_hour)+'</td><td>'+(r.median_evaluation_s==null?"·":number(r.median_evaluation_s)+" s")+'</td><td>'+(r.peak_graded_sessions||"·")+'</td><td>'+(r.peak_reviewers||"·")+'</td><td>'+format(r.provider.http_429,r.provider.requests)+'</td></tr>').join("")+'</tbody>';
const speedup=perf.post_round_2.speedup_vs_r2, rv=perf.reviews;
$("speed-note").textContent=(speedup==null?"":"Rounds after R2 averaged "+speedup.toFixed(2)+"× the R2 grading rate. ")+
 (rv.cpu_round_2.pairs&&rv.gpu.pairs?"The median two-pass review took "+number(rv.cpu_round_2.median_s)+" seconds on CPU and "+number(rv.gpu.median_s)+" seconds on GPU. ":"")+
 "The ledger records "+perf.attempts.confirmed_infrastructure+" confirmed infrastructure failures in "+perf.attempts.recorded+" recorded attempts for graded trials. Peak solvers counts overlapping graded sessions. Reviewer peaks use server samples.";
$("audit").textContent=a.unique_sessions+" graded sessions, "+a.atif_scans+" scanned traces and "+a.blind_reviews_accepted+" accepted blind reviews. Each graded result counts once.";
if(d.image_replays.images) $("audit").textContent+=" Independent image replays matched "+d.image_replays.trials+" grades and "+d.image_replays.controls+" controls across "+d.image_replays.images+" starter images.";
const ledger=a.combined_ledger;
$("cost").textContent="The full provider ledger reports "+cost(ledger.spent_usd)+", including the baseline. "+cost(ledger.reserved_usd)+" remains reserved, plus "+cost(a.interrupted_batch_allowance_usd)+" for an earlier interrupted batch."+(d.compute?" HF Jobs compute cost an estimated "+cost(d.compute.estimate_usd)+" through "+d.compute.as_of.slice(0,16).replace("T"," ")+" UTC.":" HF Jobs compute is separate.");
$("downloads").innerHTML=[["Method","method.md"],["Selection","selection.json"],["Image pins","images.json"],["Image replays","image-replays.json"],["Audit","audit.json"],["Failure breakdown ↓","diagnostics.csv"],...(d.decisions.length?[["Parent choices ↓","decisions.csv"]]:[]),...(d.has_pairs?[["Matched grades ↓","comparisons.csv"]]:[]),...(d.compute?[["HF Jobs ↓","jobs.csv"]]:[]),["Scores ↓","scores.csv"],["Trials ↓","evaluations.csv"],["Task bundles ↓","tasks.zip"],["Provider usage ↓","usage.csv"],["Dashboard ↓","dashboard.zip"]].map(([l,p])=>link((/\.(json|md)$/.test(p)?d.view:d.get)+p,l)).join("");
$("top").onclick=()=>window.scrollTo(0,0);
const jump=document.getElementById("open-evolution");
if(jump){
  const before=document.title;
  const show=active=>{
   document.documentElement.classList.toggle("show-evolution",active);
   host.hidden=!active;document.title=active?"Atlas · Tasksmith evolution":before;
   window.scrollTo(0,0);
  };
  jump.onclick=e=>{e.preventDefault();show(true);$("baseline").focus({preventScroll:true})};
  $("baseline").onclick=e=>{e.preventDefault();show(false);jump.focus({preventScroll:true})};
  show(location.hash==="#evolution"||new URLSearchParams(location.search).get("p")==="evolution.html");
}
})();
