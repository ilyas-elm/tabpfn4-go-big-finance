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


write("01_api_prices.ipynb", [
    cell("markdown", "# API prices for the plan (free)\n\nAdd your Prior Labs token as a secret named `TABPFN_TOKEN` "
         "(Kaggle: Add-ons > Secrets; Colab: the key icon), turn internet on, then run the cells in order. "
         "Nothing here spends tokens: the server prices table shapes, and no data is sent."),
    cell("code", "!pip install -q 'tabpfn-client==0.11.5'"),
    cell("code", package("config", "api", "prices")),
    cell("code", "import pandas as pd\nfrom gobig import api, prices\napi.load_token()\nprint(api.usage())\n"
         "pd.set_option('display.width', 200)\n\n"
         "for name, negatives in prices.SAMLD_TEST_OPTIONS.items():\n"
         "    q = prices.quote_plan({'samld': prices.SAMLD_POSITIVES + negatives})\n"
         "    print(f'\\nSAML-D test set: {negatives:,} negatives ({name})')\n"
         "    print(prices.by_step(q).to_string())\n"
         "    q.to_csv(f'quote_{name}.csv', index=False)"),
])  # fmt: skip
