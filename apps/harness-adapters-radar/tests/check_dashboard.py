"""Exercise aggregation and filtering with a deterministic snapshot; no server needed."""
from pathlib import Path
import json
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
MIME = {'.html':'text/html', '.css':'text/css', '.js':'application/javascript', '.json':'application/json', '.gif':'image/gif'}


def claim(metric, value, context='Budget: 1 h', **extra):
    return dict(kind='benchmark', benchmark='Terminal-Bench 2.1, '+metric,
                benchmark_group='Terminal-Bench 2.1', metric=metric, metric_group=metric,
                context=context, value=value, unit='%', method='table', direction='higher',
                evidence='Base | Adapter; paired values', source='https://huggingface.co/org/model/blob/sha/README.md', **extra)


def adapter(repo, base, claims):
    return dict(id=repo, url='https://huggingface.co/'+repo, revision='sha', base_model=[base], base_models=[base],
                harnesses=['pi'], downloads=100, status='ok', claims=claims, mentions=[],
                discovered_by=['tag:harness-adapter'], base_model_relation='adapter')


snapshot = dict(generated_at='2026-12-10T12:00:00Z',errors=[],adapters=[
    adapter('org/first','org/Base A',[
        claim('avg@3',60),claim('avg@3',80,'Budget: 4 h'),claim('pass@3',90),claim('pass^3',40),
        dict(kind='tool_calls',benchmark='Terminal-Bench 2.1',benchmark_group='Terminal-Bench 2.1',metric='Tool calls per task',metric_group='Tool calls',
             context='Budget: 1 h',value=11,base_value=10,relative_value=110,unit='calls',statistic='mean',comparator='Base',
             method='table',relative_method='adapter / base × 100',evidence='Base 10, adapter 11',source='https://huggingface.co/org/first/blob/sha/README.md'),
        dict(kind='output_tokens',benchmark='SWE-bench Pro',benchmark_group='SWE-bench Pro',metric='Output tokens',metric_group='Output tokens',
             context='Budget: 2 h',value=50,base_value=100,relative_value=50,unit='tokens',statistic='mean',
             method='table',evidence='Base 100, adapter 50',source='https://huggingface.co/org/first/blob/sha/README.md')]),
    {**adapter('org/second','org/Base A',[claim('avg@3',65)]),'harnesses':['codex']},
    adapter('org/third','org/Base B',[claim('avg@3',95)]),
    adapter('org/no-claims','org/Base B',[]),
    {**adapter('org/unrelated','org/Base B',[claim('avg@3',99)]),'harnesses':[],'discovered_by':['lineage:base_model:org/Base B']}
])

snapshot['adapters'].extend([
    {**adapter('org/Base A','org/Base A',[]),'harnesses':[],'discovered_by':[],'base_model_relation':'unspecified'},
    {**adapter('org/Base B','org/Base B',[]),'harnesses':[],'discovered_by':[],'base_model_relation':'unspecified'},
    adapter('org/unspecified','Unspecified',[dict(kind='tps',unit='tok/s',value=400)])
])

snapshot['baselines']=[{
    **adapter('org/Base A::pi','org/Base A',[claim('avg@3',50),claim('pass@3',60)]),
    'url':'https://huggingface.co/org/Base%20A','is_baseline':True
},{
    **adapter('org/Base A::hermes','org/Base A',[claim('avg@3',45)]),
    'harnesses':['hermes'],'url':'https://huggingface.co/org/Base%20A','is_baseline':True
}]

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))

    def serve(route):
        path = route.request.url.removeprefix('https://radar.test/').split('?')[0] or 'index.html'
        if path == 'assets/identities.json':
            assets=json.loads((ROOT/path).read_text())
            assets['profiles']['org']={'organization':True,'image':assets['profiles']['Qwen']['image']}
            route.fulfill(body=json.dumps(assets),content_type='application/json')
            return
        if path == 'data/radar.json':
            route.fulfill(body=json.dumps(snapshot),content_type='application/json')
            return
        file = ROOT / path
        if file.is_file() and file.resolve().is_relative_to(ROOT):
            route.fulfill(body=file.read_bytes(),content_type=MIME.get(file.suffix,'text/plain'))
        else:
            route.abort()

    page.route('https://radar.test/**',serve)
    page.route('https://huggingface.co/datasets/harness-hub/harness-adapters-radar/resolve/main/snapshot.json',lambda route:route.fulfill(body=json.dumps(snapshot),content_type='application/json'))
    page.route('https://fonts.googleapis.com/**',lambda route:route.abort())
    page.goto('https://radar.test/')
    page.wait_for_selector("#rows tr")
    assert page.locator('#rows tr').count() == 4
    assert page.locator('#top-adapters, #search, #base-tabs, #board-title').count() == 0
    assert 'Tokens/s' not in page.locator('body').inner_text()
    assert page.locator('#metric option[value="tps"]').count() == 0
    assert page.get_by_label('Sort By').count() == 1
    assert 'org/third' in page.locator('#rows tr').first.inner_text()
    page.locator('#base-summary').click()
    assert 'Unspecified' not in page.locator('#base-options').inner_text()
    assert page.locator('#base-options [data-org="org"]').count() == 1
    page.locator('#base-options [data-base="org/Base A"]').click()
    assert not page.locator('#base-filter').evaluate('(el)=>el.open')
    assert page.locator('#rows tr').count() == 3
    assert '70%' in page.locator('#rows tr').first.inner_text()
    first = page.locator('#rows tr').first
    assert first.locator('.model-link').get_attribute('href') == 'https://huggingface.co/org/first'
    assert all(link.get_attribute('href') == 'https://huggingface.co/org/first' for link in first.locator('a.metric-cell').all())
    assert first.locator('.avatar').count() == 3
    assert first.locator('a[href="https://huggingface.co/org/Base%20A"]').count() == 1
    assert '110%' in first.inner_text()
    missing=page.locator('#rows tr').filter(has_text='org/second').locator('[data-reason="different_metric"]').first
    assert missing.inner_text()=='Other evals'
    assert missing.get_attribute('title')
    purple=first.locator('td[data-metric="avg@3"] .score').evaluate('(el)=>getComputedStyle(el).color')
    teal=first.locator('td[data-metric="tool_calls"] .score').evaluate('(el)=>getComputedStyle(el).color')
    assert purple!=teal
    assert page.locator('dialog').count() == 0
    assert page.title() == 'Harness Adapters'
    assert page.get_by_role('heading',name='Harness Adapters',exact=True).count()==1
    assert page.locator('.site-header, #updated, #download, .method, footer').count()==0
    page.select_option('#metric','pass^3')
    assert 'org/first' in page.locator('#rows tr').first.inner_text()
    baseline=page.locator('#rows tr.baseline-row')
    assert baseline.count()==1
    assert baseline.locator('.baseline-line').count()==2
    assert baseline.locator('td').count()==1
    assert baseline.bounding_box()['height']<70
    assert '50%' not in baseline.inner_text()
    line=baseline.locator('[data-reference="org/Base A::pi"]')
    assert line.locator('.baseline-model').get_attribute('href')=='https://huggingface.co/org/Base%20A'
    assert line.locator('.avatar').count()==2
    line.hover()
    tooltip=page.locator('#base-reference-tooltip')
    assert tooltip.is_visible() and '50%' in tooltip.inner_text() and '60%' in tooltip.inner_text()
    page.locator('h1').hover()
    assert tooltip.is_hidden()
    line.focus()
    assert tooltip.is_visible()
    page.keyboard.press('Escape')
    assert tooltip.is_hidden()
    page.locator('#harness-summary').click()
    page.locator('[data-harness="codex"]').click()
    assert page.locator('#rows tr').count()==1
    assert 'org/second' in page.locator('#rows').inner_text()
    page.locator('#harness-summary').click()
    assert page.locator('#harness-options img').count()>=2
    page.locator('[data-harness=""]').click()
    page.locator('#base-summary').click()
    page.locator('[data-org="org"]').click()
    assert page.locator('#rows tr').count()==4
    page.select_option('#metric','avg@3')
    page.set_viewport_size({'width':390,'height':844})
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    page.route('https://huggingface.co/datasets/harness-hub/harness-adapters-radar/resolve/main/snapshot.json',lambda route:route.fulfill(body='{}',content_type='application/json'))
    page.reload()
    page.wait_for_selector('#rows tr')
    assert page.locator('#rows tr').count()==4
    assert not errors, errors
    print('Dashboard checks passed: organization/model and harness logo filters, row identities, common benchmark aggregates, sorting, direct model links, missing-value explanations, empty state, mobile width, no JS errors.')
    browser.close()
