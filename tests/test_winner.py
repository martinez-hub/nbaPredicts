from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from nbapredicts.winner import WinnerConfig, WinnerModel, fit, mirror_rule, mirrored
from tests.conftest import league_features

FAST = WinnerConfig(
    hidden=(16,), emb_dim=8, random_features=64, max_epochs=5, batch_size=64
)


def test_fit_predicts_probabilities_and_novelty(league):
    feats = league_features(*league)
    wm = fit(feats, FAST)
    out = wm.predict(feats)
    assert out["p_home"].between(0, 1).all()
    assert out["novelty"].between(0, 1).all()
    assert (out["gp_var"] > 0).all()


def test_learns_the_strength_signal():
    from tests.conftest import make_league

    feats = league_features(*make_league(n_teams=10, n_days=150, seed=1))
    train = feats[feats["season"] == 2024]
    test = feats[feats["season"] == 2025]
    wm = fit(train, WinnerConfig(max_epochs=15, random_features=256))
    p = wm.predict(test)["p_home"].to_numpy()
    acc = np.mean((p > 0.5) == (test["home_win"].to_numpy() == 1))
    assert acc > 0.6  # coin flip is 0.5; the synthetic gap is learnable


def test_saved_model_round_trips(league, tmp_path):
    feats = league_features(*league)
    wm = fit(feats, FAST)
    wm.save(tmp_path)
    loaded = WinnerModel.load(tmp_path)
    np.testing.assert_allclose(
        wm.predict(feats)["p_home"], loaded.predict(feats)["p_home"], rtol=1e-5
    )


def gp_head_by_hand(wm, x, normalize):
    """What the fitted head should give for x: the class probabilities, with
    the LayerNorm only when ``normalize`` is set, the configured mean-field
    factor and a ridge penalty of 1."""
    head = wm.model.model
    with torch.no_grad():
        z = torch.nn.functional.linear(head.feature_extractor(x), head.random_matrix)
        k = head.rff(head.normalize(z) if normalize else z)
        var = ((k @ head.covariance) * k).sum(dim=1)
        shrink = torch.sqrt(1 + var * FAST.mean_field_factor).unsqueeze(1)
        return torch.softmax(head.beta(k) / shrink / wm.model.temperature, dim=1)


@pytest.mark.parametrize("saved", [False, True])
@pytest.mark.parametrize("normalize", [False, True])
def test_predictions_use_the_gp_head_as_configured(league, tmp_path, normalize, saved):
    """EquineGP takes no argument for these settings, so an EQUINE version that
    changes one, or stops reading it, has to fail here."""
    feats = league_features(*league)
    wm = fit(feats, replace(FAST, normalize_gp_features=normalize))
    if saved:
        wm.save(tmp_path)
        wm = WinnerModel.load(tmp_path)
    x = wm._x(feats)
    expected = gp_head_by_hand(wm, x, normalize)
    torch.testing.assert_close(wm.model.predict(x).classes, expected)
    assert float(wm.model.model.rff.feature_scale) == 2.0


def test_every_model_feature_reads_from_the_away_side():
    from nbapredicts.pipeline import MODEL_FEATURES

    assert {mirror_rule(f) for f in MODEL_FEATURES} == {"flip", "swap", "same"}
    # A new feature has to say how it mirrors before the model will train.
    with pytest.raises(ValueError, match="no mirror rule"):
        mirror_rule("brand_new_feature")


def test_mirroring_twice_gives_the_game_back(league):
    feats = league_features(*league)
    from nbapredicts.features import FEATURES

    back = mirrored(mirrored(feats, FEATURES), FEATURES)
    pd.testing.assert_frame_equal(
        back[FEATURES + ["home_win"]], feats[FEATURES + ["home_win"]]
    )
    assert (back["home_side"] == 1.0 - feats["neutral"].astype(float)).all()


def test_the_away_side_gets_the_other_chance(league):
    feats = league_features(*league)
    wm = fit(feats, FAST)
    p = wm.predict(feats)["p_home"].to_numpy()
    p_away = wm.predict(mirrored(feats, wm.features))["p_home"].to_numpy()
    np.testing.assert_allclose(p + p_away, 1.0, atol=1e-6)


def test_the_stack_keeps_a_plain_head(league):
    import equine as eq

    from nbapredicts.stack import STACK_CONFIG

    assert not STACK_CONFIG.mirror and STACK_CONFIG.encoder == "mlp"
    feats = league_features(*league).assign(mkt=0.0)
    feats["s1"] = feats["elo_diff"] / 100
    wm = fit(feats, STACK_CONFIG, ["mkt", "s1"])
    assert isinstance(wm.model.embedding_model, eq.MLP) and not wm.mirror


def test_stacked_model_follows_an_informative_line():
    from nbapredicts.backtest import elo_probability
    from nbapredicts.stack import StackedWinner
    from tests.conftest import make_league

    feats = league_features(*make_league(n_teams=10, n_days=150, seed=2))
    # A sharp "market": the Elo probability, which the features only partly see.
    feats["p_close"] = elo_probability(feats)
    train = feats[feats["season"] == 2024]
    test = feats[feats["season"] == 2025]
    stacked = StackedWinner.fit(train)
    p = stacked.predict(test, test["p_close"])["p_home"].to_numpy()
    assert ((p > 0) & (p < 1)).all()
    assert np.corrcoef(p, test["p_close"])[0, 1] > 0.8


def test_backtest_runs_with_the_mirrored_model(league):
    from nbapredicts.backtest import backtest_winner

    feats = league_features(*league)
    out = backtest_winner(feats, [2025], config=FAST)
    season = out["seasons"][0]
    assert {"equine_gp", "logistic", "elo"} <= set(season)
    assert len(out["by_novelty"]) == 3


def test_a_target_teaches_chances_the_results_do_not_show():
    # results are coin flips; only the target knows that x decides the chance
    rng = np.random.default_rng(0)
    n = 1500
    x = rng.normal(size=n)
    df = pd.DataFrame(
        {
            "start": pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC"),
            "x_diff": x,
            "home_win": rng.integers(0, 2, n),
            # always the favourite, from 55% to 95%: rounding it would teach nothing
            "chance": 0.55 + 0.4 / (1 + np.exp(-1.5 * x)),
        }
    )
    config = WinnerConfig(max_epochs=25, lr=3e-3, mirror=False, encoder="mlp")
    taught = fit(df, config, ["x_diff"], target="chance").predict(df)["p_home"]
    plain = fit(df, config, ["x_diff"]).predict(df)["p_home"]
    assert np.corrcoef(taught, df["chance"])[0, 1] > 0.95
    assert taught.std() > 2 * plain.std()


def test_mirroring_flips_a_target_and_leaves_other_columns():
    df = pd.DataFrame(
        {
            "neutral": [0.0],
            "x_diff": [2.0],
            "home_win": [1],
            "chance": [0.7],
            "p": [0.4],
        }
    )
    out = mirrored(df, ["x_diff"], "chance")
    assert out["chance"].item() == pytest.approx(0.3)
    assert (out["home_win"].item(), out["x_diff"].item(), out["p"].item()) == (
        0,
        -2,
        0.4,
    )


def test_the_pick_before_a_line_follows_the_expected_line():
    from nbapredicts.stack import ExpectedLineWinner

    rng = np.random.default_rng(3)
    n = 2000
    logit = rng.normal(scale=1.0, size=n)
    p = 1 / (1 + np.exp(-logit))
    df = pd.DataFrame(
        {
            "start": pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC"),
            "expected_line": logit + rng.normal(scale=0.2, size=n),
            "p_close": p,
            "home_win": (rng.random(n) < p).astype(int),
        }
    )
    df.loc[0, "expected_line"] = np.nan  # a game whose teams had too few lines
    picks = ExpectedLineWinner.fit(df).predict(df[1:])["p_home"]
    assert np.abs(picks - df["p_close"][1:]).mean() < 0.06


def test_backtest_scores_the_early_pick_and_falls_back_to_the_features(monkeypatch):
    from nbapredicts import backtest
    from tests.conftest import make_league

    feats = league_features(*make_league(n_teams=10, n_days=150, seed=2))
    feats = feats.assign(impact_diff=0.0)
    p_close = backtest.elo_probability(feats)
    odds = pd.DataFrame({"game_id": feats["game_id"], "p_close": p_close})

    def run():
        config = replace(FAST, max_epochs=3)
        out = backtest.backtest_winner(feats, [2025], config=config, odds=odds)
        return out["seasons"][0]

    season = run()
    assert season["equine_early"]["n"] == season["market"]["n"]
    # the lines make the early pick, so it scores about as they do
    assert abs(season["equine_early"]["brier"] - season["market"]["brier"]) < 0.03
    assert season["equine_early"] != season["equine_gp"]

    # nothing to expect: the features' pick
    monkeypatch.setattr(
        backtest, "expected_line", lambda f, lines: pd.Series(np.nan, index=f.index)
    )
    season = run()
    assert season["equine_early"] == season["equine_gp"]
