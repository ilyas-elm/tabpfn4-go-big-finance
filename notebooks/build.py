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
    cell("markdown", "# API prices and timing\n\nAdd your Prior Labs token as a secret named `TABPFN_TOKEN` "
         "(Kaggle: Add-ons > Secrets; Colab: the key icon), turn internet on, then run the cells in order.\n\n"
         "1. **Prices** are free: the server prices table shapes, and no data is sent. This step shows how the "
         "price grows with training rows and test rows, and what smaller test sets would save.\n"
         "2. **Timing** spends at most 500,000 tokens, on random data. It prints what it will time before "
         "sending anything, and sends nothing if the three smallest points do not fit.\n"
         "3. **More timing** is optional: up to 1,500,000 tokens in total, counting what step 2 spent."),
    cell("code", "!pip install -q 'tabpfn-client==0.11.5'"),
    cell("code", package("api", "timing")),
    cell("markdown", "## 1. Prices (free)"),
    cell("code", "import pandas as pd\nfrom gobig import api, timing\napi.load_token()\nprint(api.usage())\n"
         "pd.set_option('display.width', 200)\n\nq = timing.quote_plan()\nprint(q.to_string(index=False))\n"
         "print(f'\\nwhole plan: {q.fits.sum()} fits, {q.tokens.sum():,} tokens\\n')\n\n"
         "options = timing.quote_options()  # the same plan with fewer negatives in the test set\n"
         "print(options.to_string(index=False), '\\n')\n\n"
         "grid = timing.cost_grid()  # one fit, by training rows and test rows\n"
         "print(grid.pivot_table(index=['model', 'train_rows'], columns='test_rows', values='tokens').to_string())\n\n"
         "q.to_csv('quote.csv', index=False); options.to_csv('quote_options.csv', index=False); "
         "grid.to_csv('cost_grid.csv', index=False)"),
    cell("markdown", "## 2. Timing, at most 500,000 tokens"),
    cell("code", "from pathlib import Path\nt = timing.run(max_total_tokens=500_000, out=Path('timing.json'))\n"
         "t.reindex(columns=['model', 'train_rows', 'test_rows', 'total_s', 'server_predict_s', 'tokens_quoted', 'server_subsample_samples'])"),
    cell("markdown", "## 3. Optional: more timing points, at most 1,500,000 tokens in total\n\n"
         "Run this only if your allowance is large enough. Points timed in step 2 are not repeated, and their "
         "tokens count against this limit."),
    cell("code", "t = timing.run(max_total_tokens=1_500_000, out=Path('timing.json'))\n"
         "t.reindex(columns=['model', 'train_rows', 'test_rows', 'total_s', 'server_predict_s', 'tokens_quoted', 'server_subsample_samples'])"),
])  # fmt: skip
