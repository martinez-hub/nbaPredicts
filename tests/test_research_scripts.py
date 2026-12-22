"""Helpers shared by the research scripts in scripts/ (evalkit.py and the
pieces the scripts import from src). Their committed results in docs/results
must stay reproducible, so each helper is checked, bit for bit, against a
reference copy of the computation that produced them."""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nbapredicts.backtest import classification_metrics
from nbapredicts.collect import Store
from nbapredicts.stack import market_logit

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
ROUNDED = [
    "impact_eval",
    "injury_text",
    "kumo_tabular",
    "lfm3_d1",
    "representation",
    "timesfm_margin",
]
REPORT_READERS = [
    "equine_features_sweep",
    "injury_text",
    "market_eval",
    "representation",
    "stack_variants",
]


@pytest.fixture()
def load(monkeypatch):
    """Import a script fresh (its module-level RNG unused), the way it runs:
    with scripts/ on sys.path so its imports of other scripts resolve."""
    monkeypatch.syspath_prepend(str(SCRIPTS))

    def _load(name: str) -> types.ModuleType:
        spec = importlib.util.spec_from_file_location(
            f"_{name}", SCRIPTS / f"{name}.py"
        )
        mod = importlib.util.module_from_spec(spec)
        # dataclasses look their module up in sys.modules while it executes
        monkeypatch.setitem(sys.modules, spec.name, mod)
        spec.loader.exec_module(mod)
        return mod

    return _load


# Reference bootstraps: rounded to 5 places, and unrounded (market_eval).
def ref_paired(rng, y, a, b, n=2000):
    d = (a - y) ** 2 - (b - y) ** 2
    boots = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    return [
        round(float(d.mean()), 5),
        *np.round(np.percentile(boots, [2.5, 97.5]), 5).tolist(),
    ]


def ref_paired_unrounded(rng, y, a, b, n=2000):
    d = (a - y) ** 2 - (b - y) ** 2
    boots = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    return [float(d.mean()), *np.percentile(boots, [2.5, 97.5]).tolist()]


def games(seed: int, n: int, int_labels: bool = False):
    r = np.random.default_rng(seed)
    y = r.integers(0, 2, n)
    return (
        y if int_labels else y.astype(float),
        r.uniform(0.05, 0.95, n),
        r.uniform(0.05, 0.95, n),
    )


# Several calls in a row, so a change in how the RNG stream is consumed shows.
CALLS = [games(1, 50), games(2, 731, int_labels=True), games(3, 2), games(4, 40)]


def run(paired) -> str:
    return json.dumps([paired(*c) for c in CALLS])


def reference(ref) -> str:
    rng = np.random.default_rng(0)
    return json.dumps([ref(rng, *c) for c in CALLS])


def test_evalkit_paired_matches_the_reference(load):
    evalkit = load("evalkit")
    rng = np.random.default_rng(0)
    assert run(lambda y, a, b: evalkit.paired(y, a, b, rng=rng)) == reference(
        ref_paired
    )
    rng = np.random.default_rng(0)
    assert run(
        lambda y, a, b: evalkit.paired(y, a, b, rng=rng, digits=None)
    ) == reference(ref_paired_unrounded)


def test_evalkit_rng_n_and_digits_are_keyword_only(load):
    evalkit = load("evalkit")
    y, a, b = CALLS[0]
    with pytest.raises(TypeError):
        evalkit.paired(y, a, b, np.random.default_rng(0))
    with pytest.raises(TypeError):
        evalkit.bootstrap(a - b, np.random.default_rng(0))


# Reference resamples of an absolute-error difference: kumo_compare's
# paired_abs, and rapm's inline one on a pandas Series.
def ref_paired_abs(rng, y, a, b, n=2000):
    d = np.abs(a - y) - np.abs(b - y)
    boots = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    return [
        round(float(d.mean()), 4),
        *np.round(np.percentile(boots, [2.5, 97.5]), 4).tolist(),
    ]


def ref_rapm(rng, d_abs):
    boots = d_abs.to_numpy()[rng.integers(0, len(d_abs), (2000, len(d_abs)))].mean(
        axis=1
    )
    return [
        round(float(d_abs.mean()), 4),
        *np.round(np.percentile(boots, [2.5, 97.5]), 4).tolist(),
    ]


def test_kumo_compare_paired_abs_draws_as_the_reference(load):
    assert run(load("kumo_compare").paired_abs) == reference(ref_paired_abs)


def test_evalkit_bootstrap_on_a_series_matches_rapm(load):
    """A Series keeps pandas' mean, which skips NaN; the resample does not."""
    evalkit = load("evalkit")
    series = [
        pd.Series(np.abs(a - y) - np.abs(b - y), index=np.arange(len(y)) * 7)
        for y, a, b in CALLS
    ]
    series[1].iloc[3] = np.nan
    rng = np.random.default_rng(0)
    new = json.dumps([evalkit.bootstrap(d, rng=rng, digits=4) for d in series])
    rng = np.random.default_rng(0)
    assert new == json.dumps([ref_rapm(rng, d) for d in series])


def test_rapm_resamples_through_evalkit():
    tree = ast.parse((SCRIPTS / "rapm.py").read_text())
    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "bootstrap"
    ]
    assert len(calls) == 1
    (call,) = calls
    assert len(call.args) == 1
    kw = {k.arg: k.value for k in call.keywords}
    assert set(kw) == {"rng", "digits"}
    assert kw["rng"].id == "RNG" and kw["digits"].value == 4
    assert "RNG.integers" not in ast.unparse(tree)


@pytest.mark.parametrize("name", ROUNDED)
def test_each_script_paired_draws_as_the_reference(load, name):
    assert run(load(name).paired) == reference(ref_paired)


def test_market_eval_paired_stays_unrounded(load):
    assert run(load("market_eval").paired) == reference(ref_paired_unrounded)


def test_train_window_uses_timesfm_margin_paired(load, monkeypatch):
    monkeypatch.delitem(sys.modules, "timesfm_margin", raising=False)
    assert run(load("train_window").paired) == reference(ref_paired)


def test_market_eval_row_json_needs_no_default(load):
    """Every value in a market_eval row is already JSON: an int, a float or a
    list of floats, so the printed line needs no ``default``."""
    me = load("market_eval")
    y, a, b = games(5, 300)
    row = {"season": 2026, "n": int(len(y))}
    row["market_close"] = classification_metrics(y, b)["brier"]
    row["equine_vs_close"] = me.paired(y, a, b)
    row["close_weights"] = np.array([0.98765, -0.123456]).round(3).tolist()

    def refuse(v):
        raise AssertionError(f"default called on {v!r}")

    text = json.dumps(row, default=refuse)
    assert text == json.dumps(row, default=lambda v: round(v, 5))
    assert text.startswith('{"season": 2026, "n": 300, "market_close": 0.')
    assert text.endswith('"close_weights": [0.988, -0.123]}')


def test_injury_reports_missing_says_to_run_the_archive(load, tmp_path):
    evalkit = load("evalkit")
    with pytest.raises(SystemExit, match=r"scripts/injury_archive\.py"):
        evalkit.injury_reports(Store(tmp_path))


def test_injury_reports_loads_the_table(load, tmp_path):
    evalkit = load("evalkit")
    store = Store(tmp_path)
    store.save(
        "injury_reports",
        pd.DataFrame({"team": ["Boston Celtics"], "player": ["A B"], "season": [2026]}),
    )
    assert evalkit.injury_reports(store)["team"].tolist() == ["Boston Celtics"]


@pytest.mark.parametrize("name", REPORT_READERS)
def test_report_readers_go_through_the_helper(name):
    text = (SCRIPTS / f"{name}.py").read_text()
    assert 'load("injury_reports")' not in text
    assert "injury_reports(store)" in text


@pytest.mark.parametrize(
    ("text", "day", "status"),
    [
        ("Expected to be out until at least Feb 20", "2017-03-01", None),
        ("Expected to be out until at least Dec 28", "2017-01-05", None),
        ("Expected to be out until at least Jan 10", "2016-12-20", "Out"),
        ("Expected to be out until at least Mar 10", "2017-03-01", "Out"),
        ("Expected to be out until at least Jan 10", "2017-01-05", "Out"),
        ("Expected to be out until at least Dec 10", "2016-12-20", None),
        ("Expected to be out until at least Nov. 3", "2016-11-01", "Out"),
        # a long absence: the date is months ahead, not last year's
        ("Expected to be out until at least Nov 15", "2017-04-10", "Out"),
        # next year's Feb 29 does not exist: unparseable, like a bad date
        ("Expected to be out until at least Feb 29", "2016-11-01", "Out"),
    ],
)
def test_cbs_out_until_across_new_year(load, text, day, status):
    assert load("availability_2012_18").cbs_status(text, day) == status


def ref_logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def test_market_logit_matches_the_reference():
    grid = np.r_[np.linspace(0, 1, 10001), -0.5, 1.5, 1e-5, 1 - 1e-5, np.nan]
    for p in (grid, grid[:, None]):
        new = market_logit(p)
        assert new.shape == p.shape
        assert new.tobytes() == ref_logit(p).tobytes()


def test_research_constants_match_src(load):
    assert load("impact_eval").IMPACT == [
        "impact_diff",
        "impact_delta_home",
        "impact_delta_away",
    ]
    assert list(load("representation").SWAP) == [
        ("rest_home", "rest_away"),
        ("b2b_home", "b2b_away"),
        ("avail_delta_home", "avail_delta_away"),
        ("impact_delta_home", "impact_delta_away"),
    ]


@pytest.fixture()
def kumo_infer(load, monkeypatch):
    """kumo_infer with Kumo's SDK stubbed (it runs in Kumo-TS's environment)."""
    sdk = types.ModuleType("sdk")
    forecasting = types.ModuleType("sdk.forecasting")
    for name in (
        "CHECKPOINT_CROSS_CHANNEL",
        "DEFAULT_BACKBONE_NAME",
        "DEVICE",
        "_load_cached_model",
        "_load_standardizer_artifact",
        "download_model_weights",
    ):
        setattr(forecasting, name, None)
    sdk.forecasting = forecasting
    monkeypatch.setitem(sys.modules, "sdk", sdk)
    monkeypatch.setitem(sys.modules, "sdk.forecasting", forecasting)
    monkeypatch.setattr(sys, "path", list(sys.path))
    return load("kumo_infer")


def windows():
    r = np.random.default_rng(7)
    ctx = r.normal(110, 12, (6, 512))
    mask = np.ones((6, 512), dtype=np.int64)
    for i, n in enumerate((512, 300, 40, 2, 1, 511)):
        mask[i, : 512 - n] = 0
        ctx[i, : 512 - n] = 0.0
    return ctx, mask


def ref_zscore(ctx, mask):
    m = mask.astype(bool)
    n = m.sum(axis=1)
    mean = np.where(m, ctx, 0).sum(axis=1) / n
    sd = np.sqrt(np.where(m, (ctx - mean[:, None]) ** 2, 0).sum(axis=1) / n) + 1e-6
    return np.where(m, (ctx - mean[:, None]) / sd[:, None], 0.0).astype(np.float32)


def test_kumo_zscore_matches_the_reference(kumo_infer):
    ctx, mask = windows()
    z, mean, sd = kumo_infer.zscore(ctx, mask)
    assert z.dtype == np.float32
    assert z.tobytes() == ref_zscore(ctx, mask).tobytes()

    def model(x_enc, input_mask):
        return types.SimpleNamespace(forecast=x_enc[:, :, -3:] * 2 + 1)

    def ref_own_scale(model, ctx, mask, device):
        m = mask.astype(bool)
        n = m.sum(axis=1)
        mean = np.where(m, ctx, 0).sum(axis=1) / n
        sd = np.sqrt(np.where(m, (ctx - mean[:, None]) ** 2, 0).sum(axis=1) / n) + 1e-6
        z = np.where(m, (ctx - mean[:, None]) / sd[:, None], 0.0).astype(np.float32)
        return kumo_infer.forecast(model, z, mask, device) * sd + mean

    new = kumo_infer.own_scale(model, ctx, mask, "cpu")
    assert new.tobytes() == ref_own_scale(model, ctx, mask, "cpu").tobytes()


def test_kumo_zscore_mean_and_sd_match_the_inline_formula(kumo_infer):
    ctx, mask = windows()
    for c in (ctx, ctx.astype(np.float32)):
        _, mean, sd = kumo_infer.zscore(c, mask)
        m = mask.astype(bool)
        n = m.sum(axis=1)
        raw_mean = np.where(m, c, 0).sum(axis=1) / n
        raw_sd = (
            np.sqrt(np.where(m, (c - raw_mean[:, None]) ** 2, 0).sum(axis=1) / n) + 1e-6
        )
        assert mean.dtype == raw_mean.dtype and sd.dtype == raw_sd.dtype
        assert mean.tobytes() == raw_mean.tobytes()
        assert sd.tobytes() == raw_sd.tobytes()


def test_kumo_finetune_takes_zscore_from_kumo_infer():
    tree = ast.parse((SCRIPTS / "kumo_finetune.py").read_text())
    defs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    imports = {
        (n.module, a.name)
        for n in tree.body
        if isinstance(n, ast.ImportFrom)
        for a in n.names
    }
    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "zscore"
    ]
    unpacked = [
        n.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        and isinstance(n.value, ast.Call)
        and getattr(n.value.func, "id", None) == "zscore"
        and len(n.targets) == 1
        and isinstance(n.targets[0], ast.Tuple)
        and len(n.targets[0].elts) == 3
    ]
    assert ("kumo_infer", "zscore") in imports
    assert "own_scale" not in defs and "zscore" not in defs
    assert len(calls) == 2 and calls == unpacked
    # mean and spread come from zscore, not a second computation
    assert "np.sqrt" not in ast.unparse(tree)


def test_pyproject_pin_is_the_one_stack_tip_rewrites():
    text = (ROOT / "pyproject.toml").read_text()
    assert len(re.findall(r"(equine\.git@)[0-9a-f]{40}", text)) == 1
