import json
import random

import numpy as np
import pytest
import torch

from trading_agent import (
    BUY,
    CLOSE,
    EquityTracker,
    OHLCV,
    QNetwork,
    TradingEnvironment,
    load_ohlcv,
    main,
    select_action,
)


def write_prices(path, delimiter=",", count=16):
    header = ["<OPEN>", "<HIGH>", "<LOW>", "<CLOSE>", "<VOL>"]
    with path.open("w", encoding="utf-8") as stream:
        stream.write(delimiter.join(header) + "\n")
        previous = 100.0
        for index in range(count):
            close = previous + (1.0 if index % 2 == 0 else -0.5)
            row = [previous, max(previous, close) + 1, min(previous, close) - 1, close, 1000 + index]
            stream.write(delimiter.join(str(value) for value in row) + "\n")
            previous = close


def test_load_ohlcv_accepts_semicolon_and_broker_headers(tmp_path):
    path = tmp_path / "quotes.csv"
    write_prices(path, delimiter=";")

    prices = load_ohlcv(path)

    assert len(prices) == 16
    assert prices.features().shape == (16, 5)
    assert np.isfinite(prices.features()).all()


def test_load_ohlcv_rejects_bad_price_rows(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("<OPEN>,<HIGH>,<LOW>,<CLOSE>,<VOL>\n100,99,98,100,10\n")

    with pytest.raises(ValueError, match="Inconsistent OHLC"):
        load_ohlcv(path)


def test_environment_charges_commission_and_ends_episode():
    path_prices = np.array([100.0, 110.0, 105.0], dtype=np.float32)
    prices = OHLCV(
        open=path_prices,
        high=path_prices + 1,
        low=path_prices - 1,
        close=path_prices,
        volume=np.ones(3, dtype=np.float32),
    )
    env = TradingEnvironment(prices, bars_count=1, commission_perc=0.1)
    env.reset()

    _, buy_reward, done = env.step(BUY)
    assert buy_reward == pytest.approx(9.9)
    assert not done
    _, terminal_reward, done = env.step(0)
    assert terminal_reward == pytest.approx(100 * (105 / 110 - 1) - 0.1)
    assert done
    with pytest.raises(RuntimeError, match="episode is complete"):
        env.step(0)


def test_action_selection_and_exposure_accounting():
    model = QNetwork(observation_size=4, hidden_size=8)
    observation = np.zeros(4, dtype=np.float32)
    action = select_action(model, observation, 1.0, random.Random(5), torch.device("cpu"))
    assert action in (0, 1, 2)

    tracker = EquityTracker(initial_capital=1_000, max_exposure=0.1, commission_perc=1)
    tracker.step(BUY, current_price=100, next_price=100, bar=0, done=False)
    assert tracker.entry_notional == pytest.approx(1_000 * 0.1 / 1.02)
    assert tracker.cash >= 0
    final_equity = tracker.step(CLOSE, current_price=100, next_price=100, bar=1, done=False)
    assert final_equity == pytest.approx(1_000 - 2 * tracker.trades[0]["entry_notional"] * 0.01)
    assert tracker.trades[0]["exit_bar"] == 1


def test_cli_trains_and_reuses_checkpoint_with_metrics_and_plots(tmp_path):
    train_csv = tmp_path / "train.csv"
    validation_csv = tmp_path / "validation.csv"
    write_prices(train_csv)
    write_prices(validation_csv)
    output = tmp_path / "output"

    assert main(
        [
            "--train-data", str(train_csv),
            "--validation-data", str(validation_csv),
            "--output-dir", str(output),
            "--bars", "2",
            "--episodes", "2",
            "--episode-steps", "4",
            "--batch-size", "2",
            "--replay-size", "16",
            "--warmup", "2",
            "--target-update", "1",
            "--seed", "4",
        ]
    ) == 0

    report = json.loads((output / "metrics.json").read_text())
    assert report["mode"] == "historical_backtest_only"
    assert report["episodes"] == 2
    assert (output / "dqn_checkpoint.pt").is_file()
    assert (output / "training_curves.png").stat().st_size > 0
    assert (output / "backtest_equity.png").stat().st_size > 0

    evaluation_output = tmp_path / "evaluation"
    assert main(
        [
            "--train-data", str(train_csv),
            "--validation-data", str(validation_csv),
            "--output-dir", str(evaluation_output),
            "--bars", "2",
            "--checkpoint", str(output / "dqn_checkpoint.pt"),
        ]
    ) == 0
    evaluated_report = json.loads((evaluation_output / "metrics.json").read_text())
    assert evaluated_report["episodes"] == 2
    assert evaluated_report["checkpoint"] == str(output / "dqn_checkpoint.pt")
