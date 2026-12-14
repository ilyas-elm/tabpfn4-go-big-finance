"""The API wrapper against a fake client: no network and no token."""

import sys
import types

import numpy as np
import pandas as pd
import pytest

from gobig import api


models = pytest.importorskip("tabpfn_client.api_models")
META = models.ClassifierMetadata(
    test_set_num_rows=20, test_set_num_cols=1, n_estimators=4, billing_model_version="v4", package_version="x",
    tabpfn_config=models.ClassifierTabPFNConfig(inference_config={"SUBSAMPLE_SAMPLES": 123}),
).model_dump(mode="json", exclude_none=True)  # fmt: skip


class Fake:
    """Scores a row by its own value, so a lost, repeated or swapped part shows up in the output."""

    fits = predicts = 0
    crash_on_wait = 0  # raise on this many-th wait for a prediction
    saved: dict = {}

    def __init__(self, pending=None):
        self._pending_predict, self.classes_ = pending, np.array([0, 1])

    @classmethod
    def create_default_for_version(cls, version, **kw):
        return cls()

    @classmethod
    def load_model(cls, path):
        return cls(cls.saved[str(path)])

    def save_model(self, path):
        path.write_text("{}")
        type(self).saved[str(path)] = self._pending_predict

    def submit_fit(self, x, y):
        type(self).fits += 1

    def wait_for_fit(self):
        return self

    def submit_predict(self, x, output_type="preds"):
        type(self).predicts += 1
        self._pending_predict = x.select_dtypes("number").iloc[:, 0].to_numpy() / 1000
        self._probas = output_type == "probas"

    def wait_for_predict(self):
        type(self).crash_on_wait -= 1
        if type(self).crash_on_wait == 0:
            raise ConnectionError("notebook died")
        p, self._pending_predict = self._pending_predict, None
        return np.c_[1 - p, p] if getattr(self, "_probas", True) else p

    def get_timings(self):
        return {"fit": {"fit_s": 1.0}, "predict": {"predict_s": 2.0}}

    @property
    def _last_meta(self):
        """Built from the real client's response type, so a renamed field breaks this test."""
        return META


@pytest.fixture
def client(monkeypatch):
    Fake.fits = Fake.predicts = Fake.crash_on_wait = 0
    Fake.saved = {}
    quotes = []

    def estimate_cost(a, b, *, model_version, n_estimators):
        quotes.append((a.shape, b.shape, model_version, n_estimators))
        return types.SimpleNamespace(estimated_cost=1000)

    mod = types.SimpleNamespace(TabPFNClassifier=Fake, TabPFNRegressor=Fake, estimate_cost=estimate_cost, __version__="t")
    monkeypatch.setitem(sys.modules, "tabpfn_client", mod)
    return quotes


DATA = pd.DataFrame({"a": np.arange(50.0)})
WANT = DATA.a.to_numpy() / 1000
ARGS = dict(task="classification", seed=0, max_tokens=50_000)


def test_run_returns_class_one_and_records_what_the_server_said(client, tmp_path):
    p, rec = api.fit_predict("v4", DATA, DATA.a > 25, DATA[:20], state=tmp_path / "s.json", **ARGS)
    assert p == pytest.approx(WANT[:20])
    assert rec["server_subsample_samples"] == 123 and rec["model_version"] == "v4" and rec["tokens_quoted"] == 1000
    assert set(rec["time"]) == {"upload_s", "fit_wait_s", "predict_s", "resumed", "total_s"}
    assert not list(tmp_path.iterdir())


def test_over_budget_run_sends_nothing(client, tmp_path):
    with pytest.raises(RuntimeError, match="nothing was sent"):
        api.fit_predict("v4", DATA, DATA.a > 25, DATA, state=tmp_path / "s.json", **(ARGS | {"max_tokens": 999}))
    assert Fake.fits == 0


@pytest.mark.parametrize("crash", [0, 1, 2, 4])
def test_split_run_survives_a_crash_without_paying_twice(client, tmp_path, monkeypatch, crash):
    """Four requests of 15, 15, 15 and 5 rows, with the notebook dying while waiting for one of them."""
    monkeypatch.setitem(api.ROW_PAIRS, "v4", 15 * len(DATA))
    Fake.crash_on_wait = crash
    run = lambda: api.fit_predict("v4", DATA, DATA.a > 25, DATA, state=tmp_path / "s.json", **ARGS)  # noqa: E731
    if crash:
        with pytest.raises(ConnectionError):
            run()
    p, rec = run()
    assert p == pytest.approx(WANT)
    assert (Fake.fits, Fake.predicts) == (1, 4) and rec["requests"] == 4
    assert rec["time"]["resumed"] is bool(crash) and (rec["time"]["total_s"] is None) is bool(crash)
    assert not list(tmp_path.iterdir())


def test_quote_splits_like_the_runs_do(client):
    assert api.quote("v3.5", 1_000_000, 600_000, 30) == 3000  # 250k test rows per request at 1M training rows
    assert [q[1][0] for q in client] == [250_000, 250_000, 100_000]
    assert client[0][2:] == ("v3.5", 8)


def test_token_paste_accidents_are_undone():
    for text in ("abc.def", " abc.def\r\n", "'abc.def'", "Bearer abc.def", 'export TABPFN_TOKEN="abc.def"', "\x1b[200~abc.\ndef\x1b[201~"):
        assert api.clean_token(text) == "abc.def"


def test_long_token_is_read_whole_and_never_shown(tmp_path):
    """Through a real pseudo-terminal: a 3,000-character paste, a refusal first, then acceptance."""
    import os
    import pty
    import select
    import time
    from pathlib import Path

    good = "k" * 3000
    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "from gobig import api\n"
        "api.token_problem = lambda t: None if t == 'k' * 3000 else 'the server answered 401'\n"
        "api.load_token(); import os; print('LEN', len(os.environ['TABPFN_TOKEN']))\n"
    ) % str(Path(api.__file__).parents[1])
    pid, fd = pty.fork()
    if pid == 0:
        os.environ.pop("TABPFN_TOKEN", None)
        os.execv(sys.executable, [sys.executable, "-c", code])
    out, sent, end = b"", 0, time.time() + 60
    while time.time() < end and b"LEN" not in out:
        if select.select([fd], [], [], 0.2)[0]:
            try:
                out += os.read(fd, 4096)
            except OSError:
                break
        if out.count(b"not saved): ") > sent:
            time.sleep(0.3)
            text = (b"wrongtoken", good.encode())[min(sent, 1)] + b"\r"
            sent += 1
            for i in range(0, len(text), 500):
                os.write(fd, text[i : i + 500])
                time.sleep(0.02)
    os.waitpid(pid, 0)
    text = out.decode(errors="ignore")
    assert "10 characters arrived" in text and "Token accepted." in text and "LEN 3000" in text
    assert "wrongtoken" not in text and "kkk" not in text
