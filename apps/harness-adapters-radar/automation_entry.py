# /// script
# requires-python = ">=3.11"
# dependencies = ["huggingface-hub>=2.1,<3", "pyyaml>=6,<7", "jsonschema>=4,<5"]
# ///
"""Download trusted, pinned job code and run it without relying on a local computer."""
import os
from pathlib import Path
import runpy
import sys
import tempfile
from huggingface_hub import snapshot_download

def main():
    revision=os.environ.get('RADAR_CODE_REVISION','')
    if len(revision)!=40 or any(c not in '0123456789abcdef' for c in revision):raise ValueError('RADAR_CODE_REVISION must pin a commit SHA')
    repo=os.environ.get('RADAR_CODE_REPO','harness-hub/harness-adapters-radar')
    root=snapshot_download(repo,repo_type='space',revision=revision,allow_patterns=['*.py','adapters.json'],local_dir=Path(tempfile.mkdtemp(prefix='harness-radar-')))
    os.chdir(root);sys.path.insert(0,root);sys.argv=['radar_jobs.py',*sys.argv[1:]]
    runpy.run_path(str(Path(root)/'radar_jobs.py'),run_name='__main__')
if __name__=='__main__':main()
