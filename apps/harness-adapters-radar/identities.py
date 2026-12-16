"""Cache public Hub avatars and harness producer logos for the static radar."""
import concurrent.futures
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).parent
DEST = ROOT / 'assets/avatars'
DEST.mkdir(parents=True, exist_ok=True)
data = json.loads((ROOT / 'data/radar.json').read_text())
adapters = [a for a in data['adapters'] if 'specified' in a.get('discovered_by', []) or any(t in ['harness-adapter','harness-adapters'] for t in a.get('tags', [])) or a.get('harnesses')]
actors = {a['id'].split('/')[0] for a in adapters}
for a in adapters:
    actors.update(b.split('/')[0] for b in a.get('base_models', []) if '/' in b)
actors.update(['openai','NousResearch','deepseek-ai','Anthropic'])
def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent':'Mozilla/5.0'}), timeout=25) as r:
        return r.read(), r.headers.get_content_type()
def download(key, url):
    body, mime = get(url)
    ext = {'image/jpeg':'jpg','image/png':'png','image/webp':'webp','image/svg+xml':'svg','image/gif':'gif'}.get(mime)
    if not ext or len(body)>5000000: raise ValueError('Invalid avatar')
    path = DEST / f'{key}.{ext}'
    path.write_bytes(body)
    return str(path.relative_to(ROOT))
def actor(name):
    for kind in ['organizations','users']:
        try:
            profile = json.loads(get(f'https://huggingface.co/api/{kind}/{name}/overview')[0])
            avatar = profile.get('avatarUrl')
            if avatar and avatar.startswith('/'):
                avatar='https://huggingface.co'+avatar
            if avatar and avatar.startswith('https://'):
                return name, {'name':profile.get('fullname') or name,'image':download('hf-'+name, avatar),'organization':kind=='organizations'}
        except Exception:
            continue
    return name, {'name':name}
with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
    profiles = dict(pool.map(actor, sorted(actors)))
harnesses = {}
for key, label, producer, source in [('pi','Pi','earendil-works','github'),('opencode','OpenCode','anomalyco','github'),('omp','Oh My Pi','can1357','github'),('codex','Codex','openai','hf'),('hermes','Hermes','NousResearch','hf'),('dsh','DeepSeek Harness','deepseek-ai','hf'),('claude-code','Claude Code','Anthropic','hf'),('openhands','OpenHands','OpenHands','github'),('openclaw','OpenClaw','openclaw','github')]:
    item={'label':label,'producer':producer}
    try:
        item['image']=profiles.get(producer,{}).get('image') if source=='hf' else download('gh-'+producer, f'https://github.com/{producer}.png?size=64')
    except Exception: pass
    harnesses[key]=item
official = {
    'omp': ('https://omp.sh/', 'https://omp.sh/favicon.svg'),
    'opencode': ('https://opencode.ai/', 'https://opencode.ai/favicon-96x96-v3.png'),
    'pi': ('https://pi.dev/', 'https://pi.dev/logo-auto.svg'),
    'hermes': ('https://hermesagent.com/', 'https://web-assets.nousresearch.com/marketing/aa21eebb271560a1691483daa2f36156746f614e/assets/hermes-agent/icon.png'),
}
for key, (site, url) in official.items():
    harnesses[key].update(image=download('official-'+key,url), website=site, logo_source=url)
harnesses['hermes-agent']=harnesses['hermes']
(ROOT/'assets/identities.json').write_text(json.dumps({'profiles':profiles,'harnesses':harnesses},indent=2)+'\n')
print(f'Cached {sum(bool(v.get("image")) for v in profiles.values())}/{len(profiles)} publisher and base avatars; {len(harnesses)} harness identities')
