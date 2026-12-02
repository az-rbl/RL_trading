import pytest

from lib.backtest import EquityTracker
from lib.environ import Actions


def test_position_sizing_and_round_trip_commission():
    tracker = EquityTracker(
        initial_capital=1_000.0,
        max_exposure=0.10,
        commission_perc=1.0,
    )

    tracker.step(Actions.Buy, current_price=100.0, next_price=100.0)
    assert tracker.entry_notional == pytest.approx(1_000.0 * 0.10 / 1.02)
    assert tracker.shares * 100.0 <= 100.0
    entry_fee = tracker.entry_fee

    final_equity = tracker.step(Actions.Close, current_price=100.0, next_price=100.0)
    assert final_equity == pytest.approx(1_000.0 - 2.0 * entry_fee)
    assert tracker.trades[0]["net_pnl"] == pytest.approx(-2.0 * entry_fee)
    assert tracker.metrics()["trade_count"] == 1


def test_full_exposure_reserves_cash_for_round_trip_fees():
    tracker = EquityTracker(
        initial_capital=1_000.0,
        max_exposure=1.0,
        commission_perc=1.0,
    )

    tracker.step(Actions.Buy, current_price=100.0, next_price=100.0)
    assert tracker.cash >= 0.0
    entry_notional = tracker.entry_notional
    final_equity = tracker.step(Actions.Close, current_price=100.0, next_price=100.0)

    assert tracker.cash >= 0.0
    assert final_equity == pytest.approx(1_000.0 - 2.0 * entry_notional * 0.01)


def test_drawdown_and_terminal_position_close():
    tracker = EquityTracker(
        initial_capital=1_000.0,
        max_exposure=0.10,
        commission_perc=0.0,
    )

    tracker.step(Actions.Buy, current_price=100.0, next_price=110.0)
    final_equity = tracker.step(
        Actions.Skip,
        current_price=110.0,
        next_price=90.0,
        done=True,
    )

    assert final_equity == pytest.approx(990.0)
    assert tracker.shares == 0.0
    assert tracker.trades[0]["net_pnl"] == pytest.approx(-10.0)
    assert tracker.metrics()["max_drawdown_pct"] == pytest.approx(100.0 * 20.0 / 1_010.0)


@pytest.mark.parametrize(
    ("initial_capital", "max_exposure", "commission_perc"),
    [
        (0.0, 0.10, 0.1),
        (1_000.0, 1.01, 0.1),
        (1_000.0, 0.10, -0.1),
    ],
)
def test_rejects_invalid_backtest_configuration(
    initial_capital, max_exposure, commission_perc
):
    with pytest.raises(ValueError):
        EquityTracker(initial_capital, max_exposure, commission_perc)
