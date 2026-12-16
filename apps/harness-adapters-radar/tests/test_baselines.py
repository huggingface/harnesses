import unittest
from baselines import from_card

A=dict(id='harness-hub/Model-pi-adapted',revision='pinned',base_models=['org/Model'],harnesses=['pi'],claims=[])

class BaselineTests(unittest.TestCase):
    def test_literal_base_column_not_adapter_and_no_rare_benchmark(self):
        card='''| Benchmark | Model | Adapter |
|---|---|---|
| Terminal-Bench 2.1, avg@3 | 50% | 70% |
| Terminal-Bench 2.1, pass@3 | 60% | 80% |
| Terminal-Bench 4.1, avg@3 | 10% | 20% |
'''
        claims=from_card(A,card)
        self.assertEqual([c['value'] for c in claims],[50,60])
        self.assertEqual([c['metric_group'] for c in claims],['avg@3','pass@3'])
        self.assertTrue(all(c['harness']=='pi' and '/pinned/README.md#L' in c['source'] for c in claims))

    def test_multi_harness_table_assigns_each_row_to_its_harness(self):
        card='''One attempt per task.
| Harness | Benchmark | Base | Adapter |
|---|---|---|---|
| pi | Terminal-Bench 2.1 | 40% | 70% |
| Hermes Agent | Terminal-Bench 2.1 | 50% | 80% |
'''
        claims=from_card({**A,'harnesses':['pi','hermes']},card)
        self.assertEqual([(c['harness'],c['value']) for c in claims],[('pi',40),('hermes',50)])

    def test_ambiguous_units_and_metric_not_inferred(self):
        card='''| Benchmark | Model | Adapter |
|---|---|---|
| Terminal-Bench 2.1 | 0.6 | 0.8 |
| Terminal-Bench 2.1 | 60% | 80% |
'''
        self.assertEqual(from_card(A,card),[])

    def test_arrow_column_preserves_base_left_value(self):
        card='''| Benchmark | avg@3: base → adapter |
|---|---|
| Terminal-Bench 2.1 | 60% → 80% |
'''
        self.assertEqual(from_card(A,card)[0]['value'],60)

    def test_multi_base_report_not_assigned_arbitrarily(self):
        self.assertEqual(from_card({**A,'base_models':['org/A','org/B']},''),[])
