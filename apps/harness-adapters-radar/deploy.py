# /// script
# requires-python = ">=3.11"
# dependencies = ["huggingface-hub>=2.1,<3"]
# ///
"""Package the dashboard, optionally publish it to a static Hugging Face Space."""
import argparse
import json
from pathlib import Path
import shutil

from huggingface_hub import HfApi
from huggingface_hub.utils import get_stored_tokens

ROOT = Path(__file__).resolve().parent
FILES = ('index.html', 'style.css', 'app.js', 'radar.js', 'README.md',
         'radar_jobs.py', 'dataset_store.py', 'tag_adapters.py', 'automation_entry.py', 'schedule_jobs.py', 'collect.py', 'revalidate.py', 'baselines.py', 'identities.py', 'llm_extraction.py', 'discovery.py', 'metrics.py', 'adapters.json', 'deploy.py', 'assets/icon.svg')


def package(destination):
    destination.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    shutil.copytree(ROOT / 'assets', destination / 'assets', dirs_exist_ok=True)
    snapshot = json.loads((ROOT / 'data/radar.json').read_text())
    target = destination / 'data/radar.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(snapshot, ensure_ascii=False, separators=(',', ':')) + '\n')
    return len(snapshot['adapters'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', default='harness-hub/harness-adapters-radar', help='Space ID; default harness-hub/harness-adapters-radar')
    parser.add_argument('--publish', action='store_true', help='Create/update the public static Space')
    args = parser.parse_args()
    destination = ROOT / '.space-build'
    count = package(destination)
    print(f'Packaged {count} model repos into {destination}')
    if not args.publish:
        return
    api = HfApi(token=get_stored_tokens().get("harness-adapters-space"))
    repo = args.repo
    if api.repo_exists(repo, repo_type='space'):
        info = api.space_info(repo)
        card = info.card_data.to_dict() if info.card_data else {}
        if info.sdk != 'static' or card.get('title') not in {'Harness Radar','The Harness Adapter Leaderboard','All Your Harness Adapters','Harness Adapters'}:
            raise ValueError(f'{repo} already exists and is not the Harness Adapter static Space')
    api.create_repo(repo, repo_type='space', space_sdk='static', exist_ok=True, private=False)
    commit = api.upload_folder(repo_id=repo, repo_type='space', folder_path=destination,
                               commit_message='Update Harness Adapters', allow_patterns=[*FILES,'assets/**','data/radar.json'],
                               delete_patterns=['leaderboard.js','data/leaderboard.json'])
    print(f'Space: https://huggingface.co/spaces/{repo}')
    print(f'Commit: {commit.oid}')


if __name__ == '__main__':
    main()
