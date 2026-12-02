# DQN stock trading example

The scripts in this directory train and evaluate a DQN policy against historical OHLCV CSV data. `lib/agent.py` provides a reusable DQN trading policy, and `run_model.py` uses it for a deterministic historical paper-trading backtest by default. It does not connect to a broker or place real orders.

## Train

From the repository root, train the feed-forward DQN using the included YNDX data:

```bash
python examples/train_model.py --run yndx
```

Training checkpoints are written under `saves/`. The convolutional example is available as `examples/train_model_conv.py`.

## Backtest

Load a trained checkpoint and evaluate it over a CSV:

```bash
python examples/run_model.py \
  --data data/YNDX_160101_161231.csv \
  --model path/to/your-checkpoint.data \
  --name yndx
```

The backtest starts with 10,000 units of capital, invests at most 10% of equity per trade, applies the configured commission (0.1% by default), and uses no leverage. Override these with `--capital`, `--max-exposure`, and `--commission`; `--max-exposure` is a fraction from greater than zero through 1. Actions are evaluated deterministically by default; `--epsilon` can opt into random actions and `--seed` controls the random seed.

The command writes `backtest-<name>.json` with trade details and return/drawdown metrics, and `equity-<name>.png` with the portfolio equity curve. Drawdown is reported but does not stop the simulation. Historical results are not a guarantee of future performance.
