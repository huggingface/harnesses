#!/bin/bash
set -eu
umask 077
dest="/data/workspaces/atlas-matrix"
mkdir -p "$dest"
tar --exclude=vm/tmp --exclude=__pycache__ --exclude='*.log' --exclude='*.token' --exclude='*.env' -cf "$dest/source.tar" .gitignore README.md pyproject.toml uv.lock tests tools atlas vm
