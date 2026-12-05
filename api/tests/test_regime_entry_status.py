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


def test_system_health_tells_ok_waiting_and_missed_apart():
    """Ana sayfa satırı: gece taraması ve gölge koşusu beklenen seans için çalıştı mı, son an geçti mi."""
    from datetime import datetime, timezone
    from api.routers.regime import system_health

    sh = dict(expected_asof="2026-12-04", last_asof="2026-12-04", decided_at="2026-12-05T10:17:11Z",
              next_deadline="2026-12-07T14:30:00Z", overdue_sessions=0, complete=True, issues=[])
    before = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)
    after = datetime(2026, 12, 7, 15, tzinfo=timezone.utc)
    ok = [dict(asof="2026-12-04", finished_at="2026-12-04T22:47:00Z")]
    h = system_health(ok, sh, before)
    assert (h["scan"]["state"], h["shadow"]["state"]) == ("OK", "OK") and h["expected_asof"] == "2026-12-04"
    assert h["scan"]["finished_at"] == "2026-12-04T22:47:00Z" and h["shadow"]["finished_at"] == "2026-12-05T10:17:11Z"
    # koştu ama eksik: tarama ertelendi, gölgede bir kural eksik
    h = system_health([dict(asof="2026-12-04", deferred="SEC_UNAVAILABLE")],
                      dict(sh, complete=False, issues=["H4: BACKLOG"]), before)
    assert (h["scan"]["state"], h["scan"]["issue"]) == ("PARTIAL", "SEC_UNAVAILABLE")
    assert (h["shadow"]["state"], h["shadow"]["issues"]) == ("PARTIAL", ["H4: BACKLOG"])
    # beklenen seans henüz yok: son andan önce "bekleniyor", sonra "kaçtı"
    old = [dict(asof="2026-12-03")]
    stale = dict(sh, last_asof="2026-12-03", complete=False)
    assert [system_health(old, stale, t)["scan"]["state"] for t in (before, after)] == ["WAITING", "MISSED"]
    assert [system_health(old, stale, t)["shadow"]["state"] for t in (before, after)] == ["WAITING", "MISSED"]
    assert system_health([], stale, before)["scan"] == dict(state="WAITING", last_asof=None, finished_at=None, issue=None)
    # gölge geçmiş bir seansı kaçırdıysa (son koşu güncel olsa bile) kayıp görünür kalır
    assert system_health(ok, dict(sh, overdue_sessions=1), before)["shadow"]["state"] == "MISSED"
    assert system_health(ok, None, before) is None


def test_entries_health_never_breaks_the_regime_response(monkeypatch):
    from api.routers import regime
    monkeypatch.setattr(regime, "system_health", lambda *a, **k: 1 / 0)
    assert regime._health([]) is None
