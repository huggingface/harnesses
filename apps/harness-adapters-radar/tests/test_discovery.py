import unittest
from types import SimpleNamespace
from discovery import discover, annotate_families


def info(repo, base=None, relation=None):
    metadata = {'base_model':base or [], 'base_model_relation':relation} if relation else {'base_model':base or []}
    return SimpleNamespace(id=repo, card_data=SimpleNamespace(to_dict=lambda:metadata), tags=[])


class FakeHub:
    def __init__(self):
        self.models = {
            'org/base':info('org/base'),
            'org/tagged':info('org/tagged', 'org/base', 'adapter'),
            'org/untagged':info('org/untagged', 'org/base', 'finetune'),
            'org/quant':info('org/quant', 'org/tagged', 'quantized'),
            'org/grandchild':info('org/grandchild', 'org/quant', 'quantized')}
        self.queries = []

    def model_info(self, repo):
        return self.models[repo]

    def list_models(self, *, filter, **kwargs):
        self.queries.append(filter)
        # Return iterators to assert the discovery exhausts all pages / yielded entries.
        if filter in {'harness-adapter','harness-adapters'}:
            return iter([self.models['org/tagged']])
        if filter == 'base_model:adapter:org/base':
            return iter([self.models['org/tagged']])
        if filter == 'base_model:finetune:org/base':
            return iter([self.models['org/untagged']])
        if filter == 'base_model:org/tagged':
            return iter([self.models['org/quant']])
        if filter == 'base_model:org/quant':
            return iter([self.models['org/grandchild']])
        return iter([])


class DiscoveryTests(unittest.TestCase):
    def test_untagged_siblings_children_and_family_roots(self):
        api = FakeHub()
        infos, reasons, errors = discover(api, ['harness-adapter','harness-adapters'], [], workers=2)
        self.assertEqual(set(infos), {'org/base','org/tagged','org/untagged','org/quant'})
        self.assertFalse(errors)
        self.assertIn('lineage:base_model:finetune:org/base', reasons['org/untagged'])
        adapters = [{'id':repo,'discovered_by':sorted(reasons[repo])} for repo in infos]
        annotate_families(adapters, infos)
        quant = next(a for a in adapters if a['id']=='org/quant')
        self.assertEqual(quant['base_models'], ['org/base'])
        self.assertEqual(quant['base_model_relation'], 'quantized')
        self.assertFalse(quant['lineage_incomplete'])

    def test_depth_zero_does_not_expand(self):
        api = FakeHub()
        infos, _, _ = discover(api, ['harness-adapter'], [], lineage_depth=0)
        self.assertEqual(list(infos), ['org/tagged'])
        self.assertEqual(api.queries, ['harness-adapter'])

    def test_depth_two_follows_new_children(self):
        infos, _, _ = discover(FakeHub(), ['harness-adapter'], [], lineage_depth=2)
        self.assertIn('org/grandchild', infos)

    def test_cycle_and_merge_do_not_loop_or_assign_invented_root(self):
        models = {'org/a':info('org/a',['org/b','org/base']), 'org/b':info('org/b','org/a'), 'org/base':info('org/base')}
        adapters = [{'id':'org/a'}]
        annotate_families(adapters, models)
        self.assertEqual(adapters[0]['base_models'], ['org/base'])
        self.assertTrue(adapters[0]['lineage_incomplete'])

    def test_query_errors_remain_visible(self):
        api = FakeHub()
        original = api.list_models
        def fail(**kwargs):
            if kwargs['filter'].startswith('base_model:finetune:'):
                raise RuntimeError('failed')
            return original(**kwargs)
        api.list_models = fail
        _, _, errors = discover(api, ['harness-adapter'], [])
        self.assertEqual(errors[0]['stage'], 'lineage-query')


if __name__ == '__main__':
    unittest.main()
