const assert = require('node:assert/strict');
const {summarize} = require('../radar.js');
const common={benchmark_group:'Terminal-Bench 2.1',context:'paired tasks',value:20};
const baseMissing=summarize([{...common,kind:'tool_calls',metric_group:'Tool calls',unit:'calls',base_value:null}]);
assert.equal(baseMissing.tool_calls.reason,'base_missing','Missing ratios must explain that the paired base was not captured');
const median=summarize([{...common,kind:'output_tokens',metric_group:'Output tokens',unit:'tokens',base_value:40,relative_value:50,statistic:'median'}]);
assert.equal(median.output_tokens.reason,'median_only');
const other=summarize([{...common,kind:'benchmark',metric_group:'pass@1',unit:'%'}]);
assert.equal(other['avg@3'].reason,'different_metric');
assert.equal(other['pass@1'].value,20,'Single-attempt scores must remain separate and visible');
const unknownScale=summarize([{...common,kind:'benchmark',metric_group:'avg@3',unit:'score'}]);
assert.equal(unknownScale['avg@3'].reason,'scale_unknown');
assert.equal(summarize([])['pass@3'].reason,'not_reported');
console.log('Coverage checks passed: missing base, median-only, different metric, unknown scale, unreported metrics.');

const speed=summarize([{kind:'tps',unit:'tok/s',value:1000,speed_phase:'prefill'},{kind:'tps',unit:'tok/s',value:40,speed_phase:'decode'}]);
assert.equal(speed.tps.value,40,'Prefill is not decoding speed');
assert.equal(summarize([{kind:'tps',unit:'tok/s',value:1000,speed_phase:'prefill'}]).tps.reason,'prefill_only');
