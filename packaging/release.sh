#!/bin/bash
# Build and check the release files. It does NOT upload anything: uploading needs your own PyPI / npm login.
#   packaging/release.sh
# Prints the exact upload commands at the end and fills the Homebrew formula's hash.
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION=$(python3 -c "import re;print(re.search(r'^version = \"(.+?)\"', open('pyproject.toml').read(), re.M).group(1))")
INIT=$(python3 -c "import re;print(re.search(r'__version__ = \"(.+?)\"', open('smem/__init__.py').read()).group(1))")
NPM=$(python3 -c "import json;print(json.load(open('packaging/npm/package.json'))['version'])")
[ "$VERSION" = "$INIT" ] && [ "$VERSION" = "$NPM" ] || { echo "versions differ: pyproject=$VERSION smem/__init__.py=$INIT npm=$NPM. Make them equal first." >&2; exit 1; }
rm -rf dist build ./*.egg-info
VENV=$(mktemp -d)/venv
python3 -m venv "$VENV"
"$VENV/bin/pip" install -q build twine
"$VENV/bin/python" -m build --sdist --wheel -o dist . >/dev/null
"$VENV/bin/twine" check dist/*
SHA=$(shasum -a 256 "dist/smem_memory-$VERSION.tar.gz" | cut -d' ' -f1)
sed -i.bak -E "s|^  sha256 \".*\"|  sha256 \"$SHA\"|; s|smem_memory-[0-9.]+\.tar\.gz|smem_memory-$VERSION.tar.gz|" packaging/homebrew/smem.rb && rm -f packaging/homebrew/smem.rb.bak
(cd packaging/npm && npm pack --dry-run >/dev/null 2>&1 && echo "npm package ok")
cat <<EOM

Built smem-memory $VERSION. Files in dist/. Homebrew formula hash updated ($SHA).
Upload with YOUR accounts (run these yourself in your own Terminal):
  1. PyPI:  $VENV/bin/twine upload dist/*          (asks for your PyPI username __token__ and an API token)
  2. npm:   cd packaging/npm && npm publish        (after: npm login)
  3. Homebrew: copy packaging/homebrew/smem.rb into a GitHub repo named homebrew-smem, under Formula/smem.rb
     (the formula only works AFTER step 1, because it installs from PyPI)
  4. Docker: pushing to GitHub main builds and publishes ghcr.io/elishmasocialtweebs/smem-memory by itself.
EOM
