import unittest
from unittest.mock import patch
from types import SimpleNamespace
import collect


class ExtractionTests(unittest.TestCase):
    def extract(self, card, metadata=None):
        return collect.extract(card, metadata or {}, 'org/adapter', 'abc123')[0]

    def test_adapter_not_base_or_delta_with_distinct_budgets(self):
        claims = self.extract('''| Benchmark | Budget | Base | Adapter | Change |
|---|---|---|---|---|
| Terminal-Bench 2.1, pass@3 | 1 h | 56.2% | **70.8%** | +14.6 |
| Terminal-Bench 2.1, pass@3 | 4 h | 69.7% | 73.0% | +3.4 |''')
        self.assertEqual([c['value'] for c in claims], [70.8, 73])
        self.assertNotEqual(claims[0]['context'], claims[1]['context'])
        self.assertIn('/abc123/README.md#L3', claims[0]['source'])

    def test_paired_metric_columns(self):
        claims = self.extract('''| Benchmark | Effort | pass^3: base → adapter | avg@3: base → adapter |
|---|---|---|---|
| SWE-bench Pro (hard 51) | high | 51.0% → 52.9% | 69.6% → 71.2% |''')
        self.assertEqual([(c['metric'], c['value']) for c in claims], [('pass^3', 52.9), ('avg@3', 71.2)])

    def test_vertical_metrics_keep_counts_and_speed_distinct(self):
        claims = self.extract('''## SWE-bench Pro
| SWE-bench Pro, 2 h | Base | LoRA |
|---|---|---|
| pass@3 (50 tasks) | 66.0% | 74.0% |
| Tool calls per solved task | 55.5 | 46.4 |
| Decode tokens/s | 41.4 | 51.5 |
| Output tokens | 23,000 | 12,000 |''')
        self.assertEqual([(c['kind'], c['value'], c['unit']) for c in claims], [('benchmark',74,'%'), ('tool_calls',46.4,'calls'), ('tps',51.5,'tok/s'), ('output_tokens',12000,'tokens')])
        self.assertEqual(claims[1]['direction'], 'lower')

    def test_speedup_is_not_a_benchmark_score(self):
        claims = self.extract("""| Benchmark | Base | Adapter |
|---|---|---|
| Terminal-Bench instructions (89) | 1 | 2.62 |""")
        self.assertEqual(claims, [])

    def test_percent_tool_reduction_sorts_higher(self):
        claims = self.extract("""## SWE-bench Pro
| Metric | Base | Adapter |
|---|---|---|
| Tool calls reduction | 0% | 22% |""")
        self.assertEqual(claims[0]['direction'], 'higher')
        self.assertEqual(claims[0]['unit'], '%')

    def test_paired_efficiency_normalizes_above_and_below_base(self):
        claims = self.extract("""## SWE-bench Pro
| Metric | Base | Adapter |
|---|---|---|
| Tool calls per solved task | 10 | 11 |
| Output tokens per solved task | 20k | 10k |""")
        self.assertAlmostEqual(claims[0]['relative_value'], 110)
        self.assertEqual(claims[0]['base_value'], 10)
        self.assertEqual(claims[1]['relative_value'], 50)
        self.assertEqual(claims[1]['base_value'], 20000)

    def test_paired_efficiency_column_and_no_zero_division(self):
        claims = self.extract("""Means per task over the tasks both models solve.
| Benchmark | Tool calls | Output tokens |
|---|---|---|
| Terminal-Bench 2.1 | 26 → 21 (−22%, [−28, −15]) | 15.8k → 9.8k |
| SWE-bench Pro | 0 → 10 | 0 → 2k |""")
        self.assertAlmostEqual(claims[0]['relative_value'], 21/26*100)
        self.assertEqual(claims[0]['statistic'], 'mean')
        self.assertNotIn('relative_value', claims[2])
        self.assertNotIn('relative_value', claims[3])

    def test_metric_normalization_keeps_pass_caret_distinct(self):
        from metrics import benchmark_name, metric_name
        self.assertEqual(metric_name('Terminal-Bench 2.1, AVG @ 3', 'benchmark'), 'avg@3')
        self.assertEqual(metric_name('pass^3: base → adapter', 'benchmark'), 'pass^3')
        self.assertNotEqual(metric_name('pass^3', 'benchmark'), metric_name('pass@3', 'benchmark'))
        self.assertEqual(benchmark_name('Terminal bench 2.1, pass@3, 1 h'), 'Terminal-Bench 2.1')
        self.assertEqual(benchmark_name('SWE-Bench Pro (hard 51), 2 h'), 'SWE-bench Pro')
        self.assertNotEqual(benchmark_name('SWE-bench Verified'), benchmark_name('SWE-bench Pro'))
        self.assertNotEqual(benchmark_name('Terminal-Bench 2.1'), benchmark_name('Terminal-Bench 4.1'))

    def test_reverse_median_pairs_keep_order_and_statistic(self):
        claims = self.extract("""Medians per task, this adapter / the base model, over tasks both solved.
| Benchmark | Generated tokens |
|---|---|
| SWE-bench Pro | 6.9k / 9.6k |""")
        self.assertEqual(claims[0]['statistic'], 'median')
        self.assertAlmostEqual(claims[0]['relative_value'], 6900/9600*100)

    def test_missing_comparator_never_creates_ratio(self):
        claims = self.extract("""## SWE-bench Pro
| Metric | Adapter |
|---|---|
| Tool calls | 11 |""")
        self.assertNotIn('relative_value', claims[0])

    def test_fraction_and_zero(self):
        self.assertEqual(collect.numeric('0/10', 'benchmark'), (0, '%'))
        self.assertIsNone(collect.numeric('3/0', 'benchmark'))
        self.assertIsNone(collect.numeric('14,058 / 39.2 / 0', 'benchmark'))
        self.assertIsNone(collect.numeric('22% fewer', 'tool_calls'))

    def test_ambiguous_prose_and_training_not_ranked(self):
        card = '''We used 22% fewer tool calls and 40% fewer output tokens.
```python
| Metric | Base | Adapter |
|---|---|---|
| Tool calls | 10 | 3 |
```
'''
        claims, mentions = collect.extract(card, {}, 'o/r', 'sha')
        self.assertEqual(claims, [])
        self.assertEqual(len(mentions), 1)

    def test_model_index_preserves_units_not_assumed_percent(self):
        claims = self.extract('', {'model-index':[{'results':[{'dataset':{'name':'Custom bench','config':'hard'}, 'metrics':[{'type':'accuracy','value':0.8}]}]}]})
        self.assertEqual(claims[0]['value'], 0.8)
        self.assertEqual(claims[0]['unit'], 'score')
        self.assertIn('hard', claims[0]['context'])

    def test_fetch_pins_card_to_model_revision(self):
        info = SimpleNamespace(sha='pinned',card_data=None,tags=[],downloads=3,likes=0,last_modified=None)
        with patch.object(collect, 'hf_hub_download', return_value=__file__) as download:
            adapter = collect.collect_one(SimpleNamespace(model_info=lambda repo: info), 'org/model')
        download.assert_called_once_with('org/model', 'README.md', revision='pinned')
        self.assertEqual(adapter['revision'], 'pinned')

    def test_invalid_curated_claim_rejected(self):
        with self.assertRaises(ValueError):
            collect.apply_curated({'id':'o/r','claims':[]}, [{'value':42}])


if __name__ == '__main__':
    unittest.main()
