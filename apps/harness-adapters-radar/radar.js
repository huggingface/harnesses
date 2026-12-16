/* Aggregation operates on reported evaluations, not pooled benchmark tasks. */
(function (root) {
  'use strict';
  const columns = [
    {key:'avg@3', label:'avg@3', unit:'%', direction:'higher'},
    {key:'pass@3', label:'pass@3', unit:'%', direction:'higher'},
    {key:'pass^3', label:'pass^3 (all 3)', unit:'%', direction:'higher'},
    {key:'pass@1', label:'pass@1', unit:'%', direction:'higher'},
    {key:'resolved', label:'Resolved', unit:'%', direction:'higher'},
    {key:'accuracy', label:'Accuracy', unit:'%', direction:'higher'},
    {key:'tool_calls', label:'Avg tool calls / base', unit:'%', direction:'lower'},
    {key:'output_tokens', label:'Avg output tokens / base', unit:'%', direction:'lower'},
    {key:'tps', label:'Tokens/s', unit:'tok/s', direction:'higher'}
  ];
  // Keep the widely used evaluation families, combining their reports per metric.
  function commonClaims(claims) {
    return claims.filter(c=>c.kind==='tps'||(['tool_calls','output_tokens'].includes(c.kind)&&c.benchmark_group==='Unspecified benchmark')||/^(Terminal-Bench(?: 2(?:\.1)?)?|SWE-bench(?: Pro| Verified| Lite)?)$/i.test(c.benchmark_group||c.benchmark||''));
  }
  function uniqueClaims(claims) {
    const seen = new Set();
    return claims.filter(c => {
      const key = JSON.stringify([c.kind,c.benchmark_group,c.metric_group,c.context,c.statistic,c.comparator,c.unit,c.value,c.base_value,c.relative_value]);
      if (seen.has(key)) return false;
      seen.add(key); return true;
    });
  }
  function summarize(claims) {
    const unique = uniqueClaims(claims), result = {};
    for (const column of columns) {
      const hasPaired = unique.some(c => c.kind === column.key && c.statistic !== 'median' && c.benchmark_group !== 'Unspecified benchmark' && c.base_value > 0 && ['calls','tokens'].includes(c.unit));
      const duplicateRatio = c => c.unit === 'ratio' && unique.some(other => other !== c && other.kind === c.kind && other.benchmark_group === c.benchmark_group && other.source === c.source && other.base_value > 0 && ['calls','tokens'].includes(other.unit));
      const selected = unique.filter(c => column.key === 'tps' ? c.kind === 'tps' && c.unit === 'tok/s' && c.speed_phase !== 'prefill' :
        ['tool_calls','output_tokens'].includes(column.key) ? c.kind === column.key && c.statistic !== 'median' && !duplicateRatio(c) && Number.isFinite(c.relative_value) && !(hasPaired && c.unit === '%' && c.benchmark_group === 'Unspecified benchmark') :
        c.kind === 'benchmark' && c.metric_group === column.key && c.unit === '%');
      const values = selected.map(c => ['tool_calls','output_tokens'].includes(column.key) ? c.relative_value : c.value);
      const source=unique.filter(c=>['tool_calls','output_tokens','tps'].includes(column.key)?c.kind===column.key:c.kind==='benchmark'&&c.metric_group===column.key);
      let reason=null;
      if(!values.length) {
        if(!source.length) reason=unique.some(c=>c.kind==='benchmark')&&!['tool_calls','output_tokens','tps'].includes(column.key)?'different_metric':'not_reported';
        else if(['tool_calls','output_tokens'].includes(column.key)) reason=source.every(c=>c.statistic==='median')?'median_only':source.every(c=>!Number.isFinite(c.relative_value))?'base_missing':'unscoped';
        else reason=column.key==='tps'&&source.every(c=>c.speed_phase==='prefill')?'prefill_only':'scale_unknown';
      }
      result[column.key] = {reason,value: values.length ? values.reduce((a,b) => a+b, 0) / values.length : null,
        count: values.length, min: values.length ? Math.min(...values) : null, max: values.length ? Math.max(...values) : null, claims:selected};
    }
    return result;
  }
  function isHarnessRepo(a) {
    return (a.discovered_by || []).includes('readme:harness-adapter') || (a.discovered_by || []).includes('specified') || (a.tags || []).some(t => t === 'harness-adapter' || t === 'harness-adapters') || (['adapter','finetune'].includes(a.base_model_relation) && Boolean((a.harnesses || []).length));
  }
  function topHarnessAdapters(adapters, limit=5) {
    const candidates = adapters.filter(a => a.base_model_relation !== 'quantized' && isHarnessRepo(a)).map(adapter => {
      const claims = adapter.claims.filter(c => c.benchmark_group === 'Terminal-Bench 2.1');
      return {adapter, metric:summarize(claims)['avg@3']};
    }).filter(item => item.metric.count);
    // Same checkpoint name, base, and evaluation set: keep the most-downloaded mirror.
    candidates.sort((a,b) => (b.adapter.downloads || 0)-(a.adapter.downloads || 0) || a.adapter.id.localeCompare(b.adapter.id));
    const seen = new Set();
    const unique = candidates.filter(item => {
      const base = item.adapter.base_model || [];
      const signature = JSON.stringify([item.adapter.id.split('/').pop().toLowerCase(),
        (Array.isArray(base) ? [...base] : [base]).sort(),
        item.metric.claims.map(c => JSON.stringify([c.metric_group,c.unit,c.value,c.base_value])).sort()]);
      if (seen.has(signature)) return false;
      seen.add(signature); return true;
    });
    return unique.sort((a,b) => b.metric.value-a.metric.value || a.adapter.id.localeCompare(b.adapter.id)).slice(0,limit);
  }
  const api = {commonClaims, columns, uniqueClaims, summarize, topHarnessAdapters, isHarnessRepo};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.RadarMetrics = api;
})(typeof window !== 'undefined' ? window : globalThis);
