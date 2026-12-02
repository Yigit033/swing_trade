"""Ana sayfadaki "alım açık mı" satırı — canlı auto-scan frenleriyle aynı karar."""
from types import SimpleNamespace

from api.routers.regime import entry_status

POLICY = SimpleNamespace(bear_block_new_entries=True, caution_max_concurrent=2)


def test_grw_buys_only_when_spy_regime_is_bull():
    assert entry_status("GRW", "BULL", POLICY) == dict(strategy="GRW", index="SPY", regime="BULL", status="OPEN")
    for regime in ("BEAR", "CAUTION", "UNKNOWN", None):
        assert entry_status("GRW", regime, POLICY)["status"] == "BLOCKED"


def test_legacy_follows_market_regime_and_policy():
    assert entry_status("LEGACY", "BEAR", POLICY)["status"] == "BLOCKED"
    out = entry_status("LEGACY", "CAUTION", POLICY)
    assert (out["status"], out["max_open"], out["index"]) == ("LIMITED", 2, "SPY")
    assert entry_status("LEGACY", "BULL", POLICY)["status"] == "OPEN"
    off = SimpleNamespace(bear_block_new_entries=False, caution_max_concurrent=2)
    assert entry_status("LEGACY", "BEAR", off)["status"] == "OPEN"


def test_retired_h6s_setting_is_read_as_grw():
    from swing_trader.small_cap.settings_models_extra import AutoScanSettings
    assert AutoScanSettings(strategy="H6S").strategy == "GRW"
    assert AutoScanSettings().strategy == "GRW" and AutoScanSettings(strategy="LEGACY").strategy == "LEGACY"


def test_regime_reports_how_many_of_last_five_closes_are_above_both_averages():
    import pandas as pd
    from swing_trader.small_cap.regime_logic import regime_from_spy_close
    up = pd.Series([100.0 + i for i in range(260)])
    r = regime_from_spy_close(up, 15.0)
    assert (r["regime"], r["bull_days_5"], r["bear_days_5"]) == ("BULL", 5, 0)
    bounce = pd.Series([300.0 - i for i in range(250)] + [60.0, 62, 64, 66, 68])         # düşüşten 5 günlük sıçrama
    r = regime_from_spy_close(bounce, 15.0)
    assert r["spy_5d_return"] > 0 and r["bull_days_5"] == 0 and r["regime"] == "BEAR"
    assert regime_from_spy_close(up, 35.0)["bull_days_5"] == 5                           # VIX > 30: yine raporlanır


def test_grw_entries_carry_recent_scans_without_internal_fields(monkeypatch):
    from api import grw_scan_log
    from api.routers import regime
    monkeypatch.setattr(grw_scan_log, "recent", lambda limit=10: [dict(asof="2026-12-01", hits=1, regime="BEAR",
                                                                     equity=1.0, risk_pct=1.0, added=[], tickers=[])])
    assert regime._grw_scans() == [dict(asof="2026-12-01", hits=1, regime="BEAR", tickers=[])]
    monkeypatch.setattr(grw_scan_log, "recent", lambda limit=10: 1 / 0)
    assert regime._grw_scans() == []
