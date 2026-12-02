#!/usr/bin/env python3
"""Train and backtest a long-only DQN trading agent on local OHLCV CSV data."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn


SKIP, BUY, CLOSE = 0, 1, 2
ACTION_NAMES = ("skip", "buy", "close")
HIDDEN_SIZE = 128


@dataclass(frozen=True)
class OHLCV:
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray

    def __len__(self) -> int:
        return len(self.close)

    def features(self) -> np.ndarray:
        previous_close = np.concatenate(([self.open[0]], self.close[:-1]))
        return np.column_stack(
            (
                self.high / self.open - 1.0,
                self.low / self.open - 1.0,
                self.close / self.open - 1.0,
                self.open / previous_close - 1.0,
                np.log1p(self.volume) / 20.0,
            )
        ).astype(np.float32)


def load_ohlcv(path: str | Path) -> OHLCV:
    """Load OHLCV columns from comma- or semicolon-separated broker CSVs."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise ValueError(f"CSV file does not exist: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        first_line = stream.readline()
        if not first_line:
            raise ValueError(f"CSV file is empty: {csv_path}")
        delimiter = ";" if first_line.count(";") > first_line.count(",") else ","
        stream.seek(0)
        reader = csv.reader(stream, delimiter=delimiter)
        header = next(reader)
        normalized_header = [column.strip().upper() for column in header]

        def find_column(name: str) -> int:
            candidates = (f"<{name}>", name)
            for candidate in candidates:
                if candidate in normalized_header:
                    return normalized_header.index(candidate)
            raise ValueError(f"CSV must contain an {name} column: {csv_path}")

        indices = {name: find_column(name) for name in ("OPEN", "HIGH", "LOW", "CLOSE", "VOL")}
        rows: dict[str, list[float]] = {name: [] for name in indices}
        for line_number, row in enumerate(reader, start=2):
            if not row or all(not value.strip() for value in row):
                continue
            try:
                values = {
                    name: float(row[index])
                    for name, index in indices.items()
                }
            except (IndexError, ValueError) as error:
                raise ValueError(f"Invalid OHLCV value on line {line_number} of {csv_path}") from error
            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError(f"Non-finite OHLCV value on line {line_number} of {csv_path}")
            if any(values[name] <= 0 for name in ("OPEN", "HIGH", "LOW", "CLOSE")):
                raise ValueError(f"Prices must be positive on line {line_number} of {csv_path}")
            if values["VOL"] < 0:
                raise ValueError(f"Volume cannot be negative on line {line_number} of {csv_path}")
            if values["HIGH"] < max(values["OPEN"], values["CLOSE"]) or values["LOW"] > min(
                values["OPEN"], values["CLOSE"]
            ):
                raise ValueError(f"Inconsistent OHLC prices on line {line_number} of {csv_path}")
            for name in rows:
                rows[name].append(values[name])

    if len(rows["CLOSE"]) < 2:
        raise ValueError(f"CSV must contain at least two valid price rows: {csv_path}")
    return OHLCV(
        open=np.asarray(rows["OPEN"], dtype=np.float32),
        high=np.asarray(rows["HIGH"], dtype=np.float32),
        low=np.asarray(rows["LOW"], dtype=np.float32),
        close=np.asarray(rows["CLOSE"], dtype=np.float32),
        volume=np.asarray(rows["VOL"], dtype=np.float32),
    )


class TradingEnvironment:
    """One-instrument environment with close-to-close rewards and no leverage."""

    def __init__(self, prices: OHLCV, bars_count: int = 10, commission_perc: float = 0.1):
        if bars_count <= 0:
            raise ValueError("bars_count must be greater than zero")
        if not math.isfinite(commission_perc) or commission_perc < 0:
            raise ValueError("commission_perc must be a non-negative finite number")
        if len(prices) <= bars_count:
            raise ValueError("price data must contain more rows than bars_count")
        self.prices = prices
        self.bars_count = bars_count
        self.commission_perc = commission_perc
        self.bar_features = prices.features()
        self.reset()

    @property
    def observation_size(self) -> int:
        return self.bars_count * self.bar_features.shape[1] + 2

    def reset(self, start: int | None = None, steps: int | None = None) -> np.ndarray:
        first = self.bars_count - 1
        if start is None:
            start = first
        if start < first or start >= len(self.prices) - 1:
            raise ValueError("start must leave a full observation window and a next bar")
        self.offset = start
        self.end = min(len(self.prices) - 1, start + steps) if steps is not None else len(self.prices) - 1
        if self.end <= self.offset:
            raise ValueError("episode must contain at least one price transition")
        self.in_position = False
        self.entry_price = 0.0
        self.done = False
        return self.observation()

    def observation(self) -> np.ndarray:
        start = self.offset - self.bars_count + 1
        window = self.bar_features[start : self.offset + 1].reshape(-1)
        unrealized_return = self.prices.close[self.offset] / self.entry_price - 1.0 if self.in_position else 0.0
        return np.concatenate(
            (window, np.asarray([float(self.in_position), unrealized_return], dtype=np.float32))
        ).astype(np.float32)

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        if self.done:
            raise RuntimeError("episode is complete; call reset before stepping again")
        if action not in (SKIP, BUY, CLOSE):
            raise ValueError("action must be skip (0), buy (1), or close (2)")

        current_price = float(self.prices.close[self.offset])
        reward = 0.0
        if action == BUY and not self.in_position:
            self.in_position = True
            self.entry_price = current_price
            reward -= self.commission_perc
        elif action == CLOSE and self.in_position:
            self.in_position = False
            self.entry_price = 0.0
            reward -= self.commission_perc

        self.offset += 1
        if self.in_position:
            reward += 100.0 * (float(self.prices.close[self.offset]) / current_price - 1.0)
        self.done = self.offset >= self.end
        if self.done and self.in_position:
            reward -= self.commission_perc
            self.in_position = False
            self.entry_price = 0.0
        return self.observation(), float(reward), self.done


class QNetwork(nn.Module):
    def __init__(self, observation_size: int, hidden_size: int = HIDDEN_SIZE):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, len(ACTION_NAMES)),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.layers(observations)


@dataclass
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class ReplayBuffer:
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("replay capacity must be greater than zero")
        self.transitions: deque[Transition] = deque(maxlen=capacity)

    def add(self, transition: Transition) -> None:
        self.transitions.append(transition)

    def sample(self, batch_size: int, rng: random.Random) -> list[Transition]:
        if batch_size > len(self.transitions):
            raise ValueError("batch_size cannot exceed the number of replay transitions")
        return rng.sample(list(self.transitions), batch_size)

    def __len__(self) -> int:
        return len(self.transitions)


def select_action(
    model: QNetwork,
    observation: np.ndarray,
    epsilon: float,
    rng: random.Random,
    device: torch.device,
) -> int:
    if rng.random() < epsilon:
        return rng.randrange(len(ACTION_NAMES))
    observation_tensor = torch.as_tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.inference_mode():
        values = model(observation_tensor)
    if values.shape != (1, len(ACTION_NAMES)):
        raise ValueError(f"QNetwork must return shape (1, {len(ACTION_NAMES)}), got {tuple(values.shape)}")
    return int(values.argmax(dim=1).item())


def train_agent(
    prices: OHLCV,
    *,
    bars_count: int,
    episodes: int,
    episode_steps: int,
    batch_size: int,
    replay_size: int,
    warmup: int,
    target_update: int,
    learning_rate: float,
    gamma: float,
    commission_perc: float,
    seed: int,
    device: torch.device,
) -> tuple[QNetwork, list[dict[str, float]]]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    env = TradingEnvironment(prices, bars_count, commission_perc)
    model = QNetwork(env.observation_size).to(device)
    target = QNetwork(env.observation_size).to(device)
    target.load_state_dict(model.state_dict())
    target.eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    replay = ReplayBuffer(replay_size)
    rng = random.Random(seed)
    history: list[dict[str, float]] = []
    global_step = 0
    update_step = 0
    total_steps = episodes * episode_steps

    for episode in range(episodes):
        latest_start = max(env.bars_count - 1, len(prices) - episode_steps - 1)
        earliest_start = env.bars_count - 1
        start = rng.randint(earliest_start, latest_start) if latest_start > earliest_start else earliest_start
        observation = env.reset(start=start, steps=episode_steps)
        episode_reward = 0.0
        losses: list[float] = []
        while not env.done:
            progress = min(global_step / max(total_steps - 1, 1), 1.0)
            epsilon = 1.0 - progress * 0.95
            action = select_action(model, observation, epsilon, rng, device)
            next_observation, reward, done = env.step(action)
            replay.add(Transition(observation, action, reward, next_observation, done))
            observation = next_observation
            episode_reward += reward
            global_step += 1

            if len(replay) >= max(batch_size, warmup):
                batch = replay.sample(batch_size, rng)
                states = torch.as_tensor(np.stack([item.state for item in batch]), device=device)
                actions = torch.as_tensor([item.action for item in batch], dtype=torch.long, device=device)
                rewards = torch.as_tensor([item.reward for item in batch], dtype=torch.float32, device=device)
                next_states = torch.as_tensor(np.stack([item.next_state for item in batch]), device=device)
                dones = torch.as_tensor([item.done for item in batch], dtype=torch.float32, device=device)

                current_q = model(states).gather(1, actions.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    next_q = target(next_states).max(dim=1).values
                    target_q = rewards + gamma * (1.0 - dones) * next_q
                loss = nn.functional.smooth_l1_loss(current_q, target_q)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                optimizer.step()
                update_step += 1
                losses.append(float(loss.item()))
                if update_step % target_update == 0:
                    target.load_state_dict(model.state_dict())

        history.append(
            {
                "episode": float(episode + 1),
                "reward": episode_reward,
                "mean_loss": float(np.mean(losses)) if losses else 0.0,
                "epsilon": 1.0 - min(global_step / max(total_steps - 1, 1), 1.0) * 0.95,
            }
        )
    return model, history


class EquityTracker:
    """Long-only portfolio accounting with fee-reserved position sizing."""

    def __init__(self, initial_capital: float, max_exposure: float, commission_perc: float):
        if not math.isfinite(initial_capital) or initial_capital <= 0:
            raise ValueError("initial_capital must be a positive finite number")
        if not math.isfinite(max_exposure) or not 0 < max_exposure <= 1:
            raise ValueError("max_exposure must be greater than 0 and at most 1")
        if not math.isfinite(commission_perc) or commission_perc < 0:
            raise ValueError("commission_perc must be a non-negative finite number")
        self.initial_capital = float(initial_capital)
        self.max_exposure = float(max_exposure)
        self.fee_rate = commission_perc / 100.0
        self.cash = float(initial_capital)
        self.shares = 0.0
        self.entry_price = 0.0
        self.entry_notional = 0.0
        self.entry_fee = 0.0
        self.entry_bar = 0
        self.held_bars = 0
        self.trades: list[dict[str, float | int]] = []
        self.equity_curve = [float(initial_capital)]

    def _close_position(self, price: float, bar: int) -> None:
        exit_notional = self.shares * price
        exit_fee = exit_notional * self.fee_rate
        gross_pnl = self.shares * (price - self.entry_price)
        fees = self.entry_fee + exit_fee
        net_pnl = gross_pnl - fees
        self.cash += exit_notional - exit_fee
        self.trades.append(
            {
                "entry_bar": self.entry_bar,
                "exit_bar": bar,
                "entry_price": self.entry_price,
                "exit_price": price,
                "shares": self.shares,
                "entry_notional": self.entry_notional,
                "gross_pnl": gross_pnl,
                "fees": fees,
                "net_pnl": net_pnl,
                "return_pct": 100.0 * net_pnl / self.entry_notional,
                "held_bars": self.held_bars,
            }
        )
        self.shares = 0.0
        self.entry_price = 0.0
        self.entry_notional = 0.0
        self.entry_fee = 0.0
        self.held_bars = 0

    def step(self, action: int, current_price: float, next_price: float, bar: int, done: bool) -> float:
        if not all(math.isfinite(price) and price > 0 for price in (current_price, next_price)):
            raise ValueError("prices must be positive finite numbers")
        if action == BUY and self.shares == 0:
            equity = self.cash
            self.entry_notional = equity * self.max_exposure / (1.0 + 2.0 * self.fee_rate)
            self.shares = self.entry_notional / current_price
            self.entry_price = current_price
            self.entry_fee = self.entry_notional * self.fee_rate
            self.entry_bar = bar
            self.cash -= self.entry_notional + self.entry_fee
        elif action == CLOSE and self.shares > 0:
            self._close_position(current_price, bar)

        if self.shares > 0:
            self.held_bars += 1
            if done:
                self._close_position(next_price, bar + 1)
        equity = self.cash + self.shares * next_price
        self.equity_curve.append(equity)
        return equity

    def metrics(self) -> dict[str, float | int]:
        peak = self.equity_curve[0]
        max_drawdown = 0.0
        for equity in self.equity_curve[1:]:
            peak = max(peak, equity)
            max_drawdown = max(max_drawdown, (peak - equity) / peak if peak > 0 else 0.0)
        count = len(self.trades)
        wins = sum(trade["net_pnl"] > 0 for trade in self.trades)
        return {
            "initial_capital": self.initial_capital,
            "final_equity": self.equity_curve[-1],
            "total_return_pct": 100.0 * (self.equity_curve[-1] / self.initial_capital - 1.0),
            "max_drawdown_pct": 100.0 * max_drawdown,
            "trade_count": count,
            "winning_trades": wins,
            "win_rate_pct": 100.0 * wins / count if count else 0.0,
        }


def backtest(
    model: QNetwork,
    prices: OHLCV,
    *,
    bars_count: int,
    initial_capital: float,
    max_exposure: float,
    commission_perc: float,
    device: torch.device,
) -> tuple[dict[str, float | int], list[dict[str, float | int]], list[float], list[int]]:
    env = TradingEnvironment(prices, bars_count, commission_perc)
    tracker = EquityTracker(initial_capital, max_exposure, commission_perc)
    observation = env.reset()
    actions: list[int] = []
    model.eval()
    with torch.inference_mode():
        while not env.done:
            observation_tensor = torch.as_tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
            action = int(model(observation_tensor).argmax(dim=1).item())
            actions.append(action)
            bar = env.offset
            next_observation, _, done = env.step(action)
            tracker.step(
                action,
                float(prices.close[bar]),
                float(prices.close[bar + 1]),
                bar,
                done,
            )
            observation = next_observation
    return tracker.metrics(), tracker.trades, tracker.equity_curve, actions


def save_plots(
    output_dir: Path,
    history: Sequence[dict[str, float]],
    prices: OHLCV,
    equity_curve: Sequence[float],
    trades: Sequence[dict[str, float | int]],
    bars_count: int,
) -> tuple[Path, Path]:
    training_plot = output_dir / "training_curves.png"
    equity_plot = output_dir / "backtest_equity.png"
    figure, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    episodes = [item["episode"] for item in history]
    axes[0].plot(episodes, [item["reward"] for item in history])
    axes[0].set_ylabel("Episode reward")
    axes[0].set_xlabel("Episode")
    axes[1].plot(episodes, [item["mean_loss"] for item in history])
    axes[1].set_ylabel("Mean DQN loss")
    axes[1].set_xlabel("Episode")
    figure.savefig(training_plot, dpi=140)
    plt.close(figure)

    figure, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True, constrained_layout=True)
    price_bars = np.arange(bars_count - 1, len(prices))
    axes[0].plot(price_bars, prices.close[bars_count - 1 :], label="Market close")
    if trades:
        entry_bars = [int(trade["entry_bar"]) for trade in trades]
        exit_bars = [int(trade["exit_bar"]) for trade in trades]
        axes[0].scatter(entry_bars, prices.close[entry_bars], marker="^", color="green", label="Buy")
        axes[0].scatter(exit_bars, prices.close[exit_bars], marker="v", color="red", label="Close position")
    axes[0].set_ylabel("Price")
    axes[0].legend()
    axes[1].plot(price_bars, equity_curve, color="purple", label="Portfolio equity")
    axes[1].set_ylabel("Equity")
    axes[1].set_xlabel("Bar")
    axes[1].legend()
    figure.savefig(equity_plot, dpi=140)
    plt.close(figure)
    return training_plot, equity_plot


def _positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return result


def _nonnegative_int(value: str) -> int:
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return result


def _finite_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise argparse.ArgumentTypeError("must be finite")
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", default="data/YNDX_150101_151231.csv")
    parser.add_argument("--validation-data", default="data/YNDX_160101_161231.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("trading_outputs"))
    parser.add_argument("--bars", type=_positive_int, default=10)
    parser.add_argument("--episodes", type=_positive_int, default=30)
    parser.add_argument("--episode-steps", type=_positive_int, default=512)
    parser.add_argument("--batch-size", type=_positive_int, default=64)
    parser.add_argument("--replay-size", type=_positive_int, default=50_000)
    parser.add_argument("--warmup", type=_positive_int, default=256)
    parser.add_argument("--target-update", type=_positive_int, default=250)
    parser.add_argument("--learning-rate", type=_finite_float, default=3e-4)
    parser.add_argument("--gamma", type=_finite_float, default=0.99)
    parser.add_argument("--capital", type=_finite_float, default=10_000.0)
    parser.add_argument("--max-exposure", type=_finite_float, default=0.10)
    parser.add_argument("--commission", type=_finite_float, default=0.1)
    parser.add_argument("--seed", type=_nonnegative_int, default=7)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", type=Path, help="Load an existing checkpoint instead of training")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.replay_size < args.batch_size:
        parser.error("--replay-size must be at least --batch-size")
    if args.warmup > args.replay_size:
        parser.error("--warmup cannot exceed --replay-size")
    if not 0.0 <= args.gamma < 1.0:
        parser.error("--gamma must be at least 0 and less than 1")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if args.capital <= 0:
        parser.error("--capital must be positive")
    if not 0.0 < args.max_exposure <= 1.0:
        parser.error("--max-exposure must be greater than 0 and at most 1")
    if args.commission < 0:
        parser.error("--commission must be non-negative")

    try:
        train_prices = load_ohlcv(args.train_data)
        validation_prices = load_ohlcv(args.validation_data)
        if len(train_prices) <= args.bars or len(validation_prices) <= args.bars:
            raise ValueError("both data files must contain more rows than --bars")
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available")
        train_env = TradingEnvironment(train_prices, args.bars, args.commission)
        model = QNetwork(train_env.observation_size).to(device)
        history: list[dict[str, float]] = []
        if args.checkpoint:
            checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
            if not isinstance(checkpoint, dict):
                raise ValueError("checkpoint must be a mapping with model metadata")
            if checkpoint.get("bars_count") != args.bars:
                raise ValueError("checkpoint bars_count does not match --bars")
            state_dict = checkpoint.get("model_state_dict")
            if not isinstance(state_dict, dict):
                raise ValueError("checkpoint is missing model_state_dict")
            model.load_state_dict(state_dict)
            saved_history = checkpoint.get("training_history", [])
            if not isinstance(saved_history, list) or not all(isinstance(item, dict) for item in saved_history):
                raise ValueError("checkpoint training_history must be a list of episode records")
            history = saved_history
            model.eval()
        else:
            model, history = train_agent(
                train_prices,
                bars_count=args.bars,
                episodes=args.episodes,
                episode_steps=args.episode_steps,
                batch_size=args.batch_size,
                replay_size=args.replay_size,
                warmup=args.warmup,
                target_update=args.target_update,
                learning_rate=args.learning_rate,
                gamma=args.gamma,
                commission_perc=args.commission,
                seed=args.seed,
                device=device,
            )

        metrics, trades, equity_curve, _ = backtest(
            model,
            validation_prices,
            bars_count=args.bars,
            initial_capital=args.capital,
            max_exposure=args.max_exposure,
            commission_perc=args.commission,
            device=device,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = args.output_dir / "dqn_checkpoint.pt"
        if not args.checkpoint:
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "bars_count": args.bars,
                    "hidden_size": HIDDEN_SIZE,
                    "seed": args.seed,
                    "training_history": history,
                },
                checkpoint_path,
            )
        else:
            checkpoint_path = args.checkpoint
        training_plot, equity_plot = save_plots(
            args.output_dir,
            history,
            validation_prices,
            equity_curve,
            trades,
            args.bars,
        )
        report = {
            "mode": "historical_backtest_only",
            "train_data": str(args.train_data),
            "validation_data": str(args.validation_data),
            "checkpoint": str(checkpoint_path),
            "bars_count": args.bars,
            "episodes": len(history),
            "capital": args.capital,
            "max_exposure": args.max_exposure,
            "commission_pct": args.commission,
            "seed": args.seed,
            **metrics,
            "trades": trades,
            "training_history": history,
            "plots": {
                "training_curves": str(training_plot),
                "backtest_equity": str(equity_plot),
            },
        }
        report_path = args.output_dir / "metrics.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({key: value for key, value in report.items() if key not in ("trades", "training_history")}, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
