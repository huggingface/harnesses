const assert = require('node:assert/strict');
const {summarize} = require('../radar.js');
const claim = (metric, value, context='1h', extra={}) => ({kind:'benchmark',benchmark_group:'Terminal-Bench 2.1',metric_group:metric,context,value,unit:'%',...extra});
const data = [claim('avg@3',60),claim('avg@3',80,'4h'),claim('avg@3',60),claim('pass@3',90),claim('pass^3',40),
  claim('avg@3',0.9,'1h',{unit:'score'}),
  claim('Tool calls',11,'1h',{kind:'tool_calls',unit:'calls',base_value:10,relative_value:110,statistic:'mean'}),
  claim('Tool calls',8,'4h',{kind:'tool_calls',unit:'calls',base_value:10,relative_value:80,statistic:'mean'}),
  claim('Tool calls',1,'4h',{kind:'tool_calls',unit:'calls',base_value:10,relative_value:10,statistic:'median'}),
  claim('Output tokens',150,'1h',{kind:'output_tokens',unit:'tokens',base_value:100,relative_value:150})];
const s=summarize(data);
assert.equal(s['avg@3'].value,70); assert.equal(s['avg@3'].count,2);
assert.equal(s['pass@3'].value,90); assert.equal(s['pass^3'].value,40);
assert.equal(s.tool_calls.value,95); assert.equal(s.tool_calls.count,2);
assert.equal(s.output_tokens.value,150);
assert.equal(s.tps.value,null); assert.equal(s.tps.count,0);
assert.equal(summarize([])['avg@3'].value,null);
console.log('Aggregation checks passed: canonical metrics, macro mean, deduplication, units, paired ratios, median exclusion, missing values.');
const {topHarnessAdapters} = require('../radar.js');
const model = (id, value, extra={}) => ({id,base_model:['org/base'],base_model_relation:'adapter',tags:['harness-adapter'],downloads:10,claims:[claim('avg@3',value)],...extra});
const ranked=topHarnessAdapters([
  model('org/first',75),model('org/second',80),model('org/third',70),model('org/fourth',65),model('org/fifth',60),model('org/sixth',55),
  model('org/quantized',99,{base_model_relation:'quantized'}),
  model('org/unrelated',99,{tags:[],base_model_relation:'finetune',harnesses:[]}),
  model('org/other-version',99,{claims:[claim('avg@3',99,'1h',{benchmark_group:'Terminal-Bench 4.1'})]}),
  model('org/pass-only',99,{claims:[claim('pass@3',99)]}),
  model('mirror/second',80,{downloads:1,claims:[claim('avg@3',80,'same context described by an LLM')]})
]);
assert.deepEqual(ranked.map(x=>x.adapter.id),['org/second','org/first','org/third','org/fourth','org/fifth']);
assert.equal(topHarnessAdapters([model('org/mean',70,{claims:[claim('avg@3',60),claim('avg@3',80,'4h')]})])[0].metric.value,70);
assert.equal(topHarnessAdapters([]).length,0);
console.log('TB2.1 top-five checks passed: avg@3 only, harness eligibility, version isolation, mirror collapse, quantization exclusion, macro averages, limit.');

const headline=claim('Output tokens',41,'headline',{kind:'output_tokens',unit:'%',benchmark_group:'Unspecified benchmark',relative_value:59});
assert.equal(summarize([...data,headline]).output_tokens.value,150);
assert.equal(summarize([headline]).output_tokens.value,59);

const {isHarnessRepo}=require('../radar.js');
assert.ok(isHarnessRepo({discovered_by:['specified']}));
assert.ok(!isHarnessRepo({base_model_relation:'finetune',harnesses:[]}));

const common = require('../radar.js').commonClaims;
assert.equal(common([
 {kind:'benchmark',benchmark_group:'Terminal-Bench 2.1'},
 {kind:'benchmark',benchmark_group:'SWE-bench Pro'},
 {kind:'benchmark',benchmark_group:'Terminal-Bench 4.1'},
 {kind:'benchmark',benchmark_group:'SmolEnvs'},
 {kind:'tps',benchmark_group:'Speed'}
]).length,3);
console.log('Simple radar includes established benchmark families and explicit speed, omitting rare evaluations.');
