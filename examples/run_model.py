#!/usr/bin/env python3
import argparse
import json
import numpy as np
import pathlib

from lib import environ, data, models, backtest
from lib.agent import DQNTradingAgent

import torch

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--data", required=True, help="CSV file with quotes to run the model")
    parser.add_argument("-m", "--model", required=True, help="Model file to load")
    parser.add_argument("-b", "--bars", type=int, default=10, help="Count of bars to feed into the model")
    parser.add_argument("-n", "--name", required=True, help="Name to use in output images")
    parser.add_argument("--commission", type=float, default=0.1, help="Commission size in percent, default=0.1")
    parser.add_argument("--conv", default=False, action="store_true", help="Use convolution model instead of FF")
    parser.add_argument("--capital", type=float, default=10_000.0, help="Initial portfolio capital")
    parser.add_argument("--max-exposure", type=float, default=0.10,
                        help="Maximum fraction of portfolio equity invested per trade, from 0 to 1")
    parser.add_argument("--epsilon", type=float, default=0.0,
                        help="Optional random-action probability; default is deterministic")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    args = parser.parse_args()

    if not 0.0 <= args.epsilon <= 1.0:
        parser.error("--epsilon must be between 0 and 1")
    if args.bars <= 0:
        parser.error("--bars must be greater than 0")
    if not np.isfinite(args.capital) or args.capital <= 0:
        parser.error("--capital must be a positive finite number")
    if not np.isfinite(args.max_exposure) or not 0.0 < args.max_exposure <= 1.0:
        parser.error("--max-exposure must be greater than 0 and at most 1")
    if not np.isfinite(args.commission) or args.commission < 0:
        parser.error("--commission must be a non-negative finite number")

    prices = data.load_relative(args.data)
    if len(prices.close) <= args.bars:
        parser.error("CSV must contain more bars than the --bars observation window")
    env = environ.StocksEnv({"TEST": prices}, bars_count=args.bars, reset_on_close=False, commission=args.commission,
                            state_1d=args.conv, random_ofs_on_reset=False, reward_on_close=False, volumes=False)
    if args.conv:
        net = models.DQNConv1D(env.observation_space.shape, env.action_space.n)
    else:
        net = models.SimpleFFDQN(env.observation_space.shape[0], env.action_space.n)

    net.load_state_dict(torch.load(args.model, map_location=lambda storage, loc: storage, weights_only=True))
    agent = DQNTradingAgent(net, epsilon=args.epsilon, seed=args.seed)

    tracker = backtest.EquityTracker(
        initial_capital=args.capital,
        max_exposure=args.max_exposure,
        commission_perc=args.commission,
    )
    obs, _ = env.reset(seed=args.seed)
    offset = args.bars
    total_reward = 0.0
    rewards = [total_reward]

    def close_price(index):
        return float(prices.open[index] * (1.0 + prices.close[index]))

    while True:
        action = agent.act(obs)
        obs, reward, done, _, _ = env.step(action.value)
        total_reward += reward
        rewards.append(total_reward)
        offset += 1
        tracker.step(
            action,
            close_price(offset - 1),
            close_price(offset),
            done=done,
        )
        if done:
            break

    metrics = tracker.metrics()
    report = {
        "mode": "historical_backtest_only",
        "data": str(pathlib.Path(args.data)),
        "model": str(pathlib.Path(args.model)),
        "model_type": "conv1d" if args.conv else "feed_forward",
        "bars_count": args.bars,
        "commission_pct": args.commission,
        "max_exposure": args.max_exposure,
        "drawdown_policy": "report_only",
        "epsilon": args.epsilon,
        "seed": args.seed,
        **metrics,
        "trades": tracker.trades,
    }
    report_path = pathlib.Path(f"backtest-{args.name}.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "trades"}, indent=2))
    print(f"Detailed report: {report_path}")

    plt.clf()
    plt.plot(tracker.equity_curve)
    plt.title("Portfolio equity, data=%s" % args.name)
    plt.xlabel("Bar")
    plt.ylabel("Equity")
    plt.savefig("equity-%s.png" % args.name)

    plt.clf()
    plt.plot(rewards)
    plt.title("Total reward, data=%s" % args.name)
    plt.ylabel("Reward, %")
    plt.savefig("rewards-%s.png" % args.name)
