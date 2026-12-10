# Security policy

## Reporting a vulnerability

Please report a vulnerability in InstaNovo privately, through GitHub's
[security advisory form](https://github.com/instadeepai/InstaNovo/security/advisories/new),
not in a public issue, discussion or pull request.

A useful report says:

- which InstaNovo version you use (`pip show instanovo`), and how you installed it,
- what an attacker can do, and what they need for it (a file they supply, a network position, a
  command-line flag, ...),
- the steps, file or code that reproduce it.

We reply in the advisory, keep you informed while we work on a fix, and credit you in the
published advisory unless you ask us not to.

A vulnerability in one of InstaNovo's dependencies belongs with that project. If it is
reachable through InstaNovo in a way the dependency's own advisory doesn't cover, report that
here too.

## Supported versions

Fixes are released in the newest InstaNovo version on PyPI. Please check that a problem is still
there in that version before reporting it.

## What InstaNovo trusts

InstaNovo runs on your machine with your permissions. Some of its inputs can run code or reach the
network, so treat them with the same care as code:

- **Checkpoints.** InstaNovo loads model checkpoints with PyTorch's weights-only unpickler, which
  only accepts tensors, built-in containers and the configuration types InstaNovo saves. That
  unpickler has had vulnerabilities of its own, so load only checkpoints you trust: the released
  models InstaNovo downloads itself, or ones you trained. Keep PyTorch up to date.
- **Knapsack folders.** Knapsack beam search reads a `parameters.pkl` file with Python's
  `pickle`, which can run any code. Use knapsack folders you built yourself, never ones you
  received.
- **Configuration files and command-line overrides.** They choose which files are read and
  written, and which remote services are contacted (S3, MLflow, Hugging Face). Run only
  configurations you trust.
- **Spectrum files** (`.mgf`, `.mzML`, `.mzXML`, `.parquet`, ...) are data. A spectrum file that
  makes InstaNovo run code, or read or write a file it was not asked to, is a vulnerability: please
  report it.

## Known advisories in dependencies

We check the dependency versions in `uv.lock` against [OSV](https://osv.dev/). The check found no
advisories on 2026-12-10. When it finds one, we publish our assessment in an
[OpenVEX](https://openvex.dev) document, `vex.openvex.json`, in this repository: whether InstaNovo
is affected, and what to do if it is. The check reads only the lockfile, so it needs no install and
no GPU:

```bash
uv run python - <<'PY'
import json, pathlib, tomllib, urllib.request
lock = tomllib.loads(pathlib.Path("uv.lock").read_text())
pairs = sorted({(p["name"], p["version"].split("+")[0])
                for p in lock["package"] if p.get("version")})
queries = [{"package": {"name": n, "ecosystem": "PyPI"}, "version": v} for n, v in pairs]
for i in range(0, len(queries), 200):
    chunk = queries[i:i + 200]
    req = urllib.request.Request(
        "https://api.osv.dev/v1/querybatch",
        data=json.dumps({"queries": chunk}).encode(),
        headers={"Content-Type": "application/json"},
    )
    results = json.load(urllib.request.urlopen(req, timeout=120)).get("results", [])
    for query, result in zip(chunk, results):
        for v in result.get("vulns") or []:
            print(query["package"]["name"], query["version"], v["id"])
PY
```

`uv.lock` resolves every platform and extra at once, so a package can appear at more than one
version, and the audit covers each. An install resolved without the lockfile can get other
versions: run `pip-audit` in that environment instead.

The licences of the third-party binaries an install downloads, some of them proprietary, are in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
