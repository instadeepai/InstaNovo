"""Keep the old addresses of renamed docs pages working.

The mkdocs-gen-files plugin runs this script while the site builds. For each renamed page, it writes a
small page at the old address that sends the browser on to the new one. So links to the old address,
such as search results, still lead to the page.
"""

from __future__ import annotations

import posixpath

import mkdocs_gen_files

# Old address to new one, relative to the site root.
MOVED = {
    "notebooks/InstaNovo-P": "notebooks/introducing_instanovo-p",
    "notebooks/introducing_the_next_generation_of_InstaNovo_models": "notebooks/introducing_instanovo_v1.1.0",
    "blog/introducing-instanovo-p-a-de-novo-sequencing-model-for-phosphoproteomics": "blog/introducing_instanovo-p",
    "blog/introducing-the-next-generation-of-instanovo-models": "blog/introducing_instanovo_v1.1.0",
}

REDIRECT_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Moved</title>
<link rel="canonical" href="{target}">
<meta http-equiv="refresh" content="0; url={target}">
</head>
<body>
<p>This page has moved to <a href="{target}">{name}</a>.</p>
</body>
</html>
"""

for old, new in MOVED.items():
    # The page at the old address is served as <old>/index.html, so the link is relative to <old>.
    target = posixpath.relpath(new, old) + "/"
    with mkdocs_gen_files.open(f"{old}/index.html", "w") as file:
        file.write(REDIRECT_PAGE.format(target=target, name=posixpath.basename(new)))
