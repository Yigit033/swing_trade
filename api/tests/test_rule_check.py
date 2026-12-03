"""Ana kural canlı ↔ geçmiş test kıyas kartı (api/rule_check.py) — saf hesap."""
import pytest

from api.rule_check import LIMITS, MIN_TRADES, rule_check


def _t(i, entry, exit_, stop, size=10):
    pnl = (exit_ - entry) * size
    return dict(status="CLOSED", exit_date=f"2026-12-{i:02d}", entry_price=entry, position_size=size,
                initial_stop=stop, realized_pnl=pnl, realized_pnl_pct=100 * (exit_ / entry - 1))


def test_no_trades_yet_waits_and_still_shows_the_test_reference():
    r = rule_check([], 0.20, 1.5, 10_000.0)
    assert (r["status"], r["closed"], r["flags"]) == ("BEKLIYOR", 0, [])
    assert r["reference"]["win_rate_pct"] == [17.2, 33.3] and r["limits"]["max_dd_pct"] == -25.0


def test_measures_net_of_cost_in_r_and_waits_below_twenty_trades():
    rows = [_t(1, 100, 95, 95), _t(2, 100, 130, 95)]                    # −1R ve +6R (maliyet öncesi)
    r = rule_check(rows, 0.20, 1.5, 10_000.0)
    assert r["status"] == "BEKLIYOR" and r["closed"] == 2 and r["win_rate_pct"] == 50.0
    assert r["avg_loser_r"] == pytest.approx((-5 - 0.20 - 0.3) / 5, abs=1e-3)       # ücret: 2 × 1,5 $ / 1.000 $ = %0,3
    assert r["avg_winner_r"] == pytest.approx((30 - 0.20 - 0.3) / 5, abs=1e-3)
    assert r["top5_excluded_return_pct"] is None                                    # 5 işlemden azken anlamsız
    assert r["net_total_usd"] == pytest.approx(250 - 2 * (2.0 + 3.0), abs=0.01)


def test_matches_the_test_profile_after_twenty_trades():
    rows = [_t(i + 1, 100, 95, 95) for i in range(15)] + [_t(16 + i, 100, 135, 95) for i in range(5)]
    r = rule_check(rows, 0.20, 1.5, 10_000.0)
    assert (r["status"], r["flags"], r["win_rate_pct"]) == ("UYUMLU", [], 25.0)
    assert r["top5_excluded_return_pct"] < 0 < r["net_total_pct"]                   # kâr 5 işlemde: testteki gibi


def test_alarms_when_winners_are_small_or_win_rate_is_out_of_range():
    rows = [_t(i + 1, 100, 95, 95) for i in range(19)] + [_t(20, 100, 106, 95)]     # %5 kazanma, kazanan ~1R
    r = rule_check(rows, 0.20, 1.5, 10_000.0)
    assert r["status"] == "ALARM" and set(r["flags"]) == {"WIN_RATE", "WINNER_SIZE"}


def test_drawdown_alarm_fires_even_before_twenty_trades():
    rows = [_t(i + 1, 100, 60, 92, size=70) for i in range(1)]                      # tek işlemde −2.800 $ (−%28)
    r = rule_check(rows, 0.20, 1.5, 10_000.0)
    assert r["closed"] < MIN_TRADES and r["status"] == "ALARM" and r["flags"] == ["MAX_DD"]
    assert r["max_dd_pct"] <= LIMITS["max_dd_pct"]
