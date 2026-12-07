"""Write notebooks that carry their own copy of the code, so they run before the repo is public."""

import json
from pathlib import Path

HERE = Path(__file__).parent
SRC = HERE.parent / "src" / "gobig"


def cell(kind: str, text: str) -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    return c | ({"outputs": [], "execution_count": None} if kind == "code" else {})


def write(name: str, cells: list[dict]) -> None:
    meta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
    for i, c in enumerate(cells):
        c["id"] = f"c{i}"
    (HERE / name).write_text(
        json.dumps({"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}, indent=1) + "\n"
    )


def package(*modules: str) -> str:
    body = "import os\nos.makedirs('gobig', exist_ok=True)\nopen('gobig/__init__.py', 'w').close()\n"
    for m in modules:
        body += f"open('gobig/{m}.py', 'w').write({(SRC / (m + '.py')).read_text()!r})\n"
    return body


write("01_api_timing.ipynb", [
    cell("markdown", "# API timing and quota check\n\nAdd your Prior Labs token as a secret named `TABPFN_TOKEN` "
         "(Kaggle: Add-ons > Secrets; Colab: the key icon), turn internet on, then run the cells in order.\n\n"
         "- **Quote** is free: it prices the whole plan from table shapes.\n"
         "- **Run** spends tokens, up to the limit in its cell, on random data. It starts with the cheapest runs."),
    cell("code", "!pip install -q 'tabpfn-client==0.11.4'"),
    cell("code", package("api", "timing")),
    cell("markdown", "## Quote the whole plan (free)"),
    cell("code", "!python -c \"from gobig import api; api.load_token()\" && echo token found\n"
         "from gobig import api, timing\napi.load_token()\nprint(api.usage())\nq = timing.quote_plan()\n"
         "print(q.to_string(index=False))\nprint(f'\\nwhole plan: {q.fits.sum()} fits, {q.tokens.sum():,} tokens')\n"
         "q.to_csv('quote.csv', index=False)"),
    cell("markdown", "## Time small runs (spends tokens, up to the limit below)"),
    cell("code", "from pathlib import Path\nt = timing.run(max_total_tokens=1_500_000, out=Path('timing.json'))\n"
         "t[['model', 'train_rows', 'test_rows', 'total_s', 'tokens_quoted', 'server_subsample_samples']]"),
])  # fmt: skip
