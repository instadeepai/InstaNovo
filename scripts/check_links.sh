#!/usr/bin/env bash
# Check the repository's links with lychee: every Markdown file and notebook, and the URLs in the Python
# sources' docstrings and comments. Settings and exclusions are in lychee.toml.
#
#   scripts/check_links.sh --offline              # links to files in the repository only, no network
#   scripts/check_links.sh --include-fragments    # every link, and the anchors of external pages
#
# Other arguments go to lychee too. Without lychee on PATH, the script downloads the pinned release (Linux
# x86_64) and checks its SHA-256 before running it.
set -euo pipefail

LYCHEE_VERSION=0.24.2
# SHA-256 of lychee-x86_64-unknown-linux-gnu.tar.gz in that release.
LYCHEE_SHA256=1f4e0ef7f6554a6ed33dd7ac144fb2e1bbed98598e7af973042fc5cd43951c9a

cd "$(git rev-parse --show-toplevel)"

lychee=$(command -v lychee || true)
if [ -z "$lychee" ]; then
  dir=$(mktemp -d)
  archive="$dir/lychee.tar.gz"
  curl -sSfL -o "$archive" \
    "https://github.com/lycheeverse/lychee/releases/download/lychee-v${LYCHEE_VERSION}/lychee-x86_64-unknown-linux-gnu.tar.gz"
  echo "$LYCHEE_SHA256  $archive" | sha256sum -c --quiet -
  tar -xzf "$archive" -C "$dir"
  lychee="$dir/lychee-x86_64-unknown-linux-gnu/lychee"
fi

# Links to files on the public repository's main branch are checked against this checkout. The public
# repository holds the files this one publishes, and a new file reaches it only when they are synced.
# The docs build adds the notebooks in notebooks/ to the site as docs/notebooks/, so links to those
# pages are checked against notebooks/.
exec "$lychee" --config lychee.toml --no-progress \
  --remap "^https://github\.com/instadeepai/InstaNovo/(blob|tree)/main/(.+)\$ file://$PWD/\$2" \
  --remap "^file://$PWD/docs/notebooks/(.+)\$ file://$PWD/notebooks/\$1" \
  "$@" \
  './**/*.md' './**/*.ipynb' './instanovo/**/*.py' './scripts/**/*.py' './docs/**/*.py'
