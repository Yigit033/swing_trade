"""Gölge koşucu uçtan uca (sahte veri kaynağı, SQLite defter, ağ yok)."""
from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from swing_trader.shadow import rules, runner
from swing_trader.shadow.ledger import ShadowLedger

NY = ZoneInfo("America/New_York")


class FakeSrc:
    class SecIndexMissing(Exception):
        pass

    def __init__(self):
        days = rules.sessions_between(date(2025, 1, 2), date(2025, 9, 30))
        n = len(days)
        close = 20 + np.linspace(0, 4, n)             # yavaş yükselen, stop'a değmeyen seri
        self.bars = {}
        for t, mult in (("ABC", 1.0), ("XYZ", 1.5), ("IWM", 10.0), ("SPY", 20.0)):
            c = close * mult
            self.bars[t] = pd.DataFrame(dict(Date=pd.to_datetime(days), Open=c * 0.999, High=c * 1.01,
                                             Low=c * 0.99, Close=c, Volume=1e6))
        self.bars["^VIX"] = pd.DataFrame(dict(Date=pd.to_datetime(days), Open=15.0, High=15.5, Low=14.5,
                                              Close=15.0, Volume=0.0))
        self.filings = {}
        self.vce = {}                                    # asof → [(ticker, dv20)]
        self.champion = []
        self.grw = {}                                    # Ek W: asof → [dict(ticker, cap, close, low, dv20, key)]
        self.growth = {}                                 # Ek W: sembol → growth_check sonucu
        self.growth_calls = []
        self.wide = {}                                   # Ek AF: asof → [dict(ticker, kind, cap, close, low, dv20, key)]
        self.dip = {}                                    # Ek AH: asof → [dict(ticker, cap, close, rsi2, sma200, sma50, dv20, key)]
        self.pbk = {}                                    # Ek AH: asof → [dict(ticker, cap, close, low, dv20, key)]
        self.universe_calls = 0

    def grw_hits(self, asof):
        hits = self.grw.get(asof, [])
        return dict(hits=[dict(h) for h in hits], wide=[dict(w) for w in self.wide.get(asof, [])], stats=dict(candidates=len(hits), fetched=len(hits),
                                                           current_bar=len(hits), vce=len(hits), in_pool=len(hits)))

    def dip_hits(self, asof, caps, caps_day):
        hits = self.dip.get(asof, [])
        return dict(hits=[dict(h) for h in hits], bars={}, stats=dict(universe=len(caps), fetched=len(caps),
                                                                      current_bar=len(caps), in_pool=len(caps), signals=len(hits)))

    def pbk_hits(self, asof, have=None):
        hits = self.pbk.get(asof, [])
        return dict(hits=[dict(h) for h in hits], stats=dict(candidates=len(hits), fetched=len(hits),
                                                             current_bar=len(hits), signals=len(hits), in_pool=len(hits)))

    def growth_check(self, ticker, day):
        self.growth_calls.append((ticker, day))
        return dict(self.growth.get(ticker, dict(known=False, ok=False)))

    def live_vce_hits(self, asof):
        return dict(hits=[dict(ticker=t, dv20=v, close=1.0) for t, v in self.vce.get(asof, [])],
                    stats=dict(universe=2, fetched=2, current_bar=2, vce=len(self.vce.get(asof, []))))

    def champion_trades(self, since):
        return self.champion

    def dilution_flags(self, rows):
        return {str(r["id"]): ([dict(form="424B5", date="2025-06-01")] if r["ticker"] == "DIL" else [])
                for r in rows}

    def candidate_universe(self):
        return {"ABC", "XYZ"}

    def mom_universe(self):                              # Ek U: büyük hisse adayları {sembol: piyasa değeri}
        self.universe_calls += 1
        return {"ABC": 2e10, "XYZ": 3e10}

    def earnings_reporters(self, start, end):
        return pd.DataFrame({"Marketcap": [1e9, 5e12]}, index=["ABC", "MEGA"])

    def earnings_rows(self, t):
        assert t == "ABC", "evren/cap ön filtresi MEGA'yı elemeliydi"
        return [dict(ts="2025-06-12T16:05:00-04:00", est=0.50, rep=0.575, surprise=15.0),
                dict(ts="2025-03-12T16:05:00-04:00", est=0.50, rep=0.60, surprise=20.0)]

    def fetch_bars(self, tickers, start, end):
        return {t: b[(b.Date >= pd.Timestamp(start)) & (b.Date <= pd.Timestamp(end))].reset_index(drop=True)
                for t, b in self.bars.items() if t in set(tickers)}

    def shares_outstanding(self, t):
        return 50e6

    def fetch_form4_filings(self, day):
        if day.weekday() >= 5:
            raise self.SecIndexMissing(str(day))
        return self.filings.get(day, [])


def _buy(acc, cik, sym, day, value):
    return dict(form="4", accession=acc, filing_date=day, symbol=sym,
                owners=[dict(cik=cik, relationship="Director")],
                transactions=[dict(code="P", acquired="A", shares=str(value / 10), price="10")])


def test_h5_signal_lifecycle_pending_open_closed(tmp_path):
    L, src = ShadowLedger(str(tmp_path / "s.db")), FakeSrc()
    out = runner.run_shadow_daily(now=datetime(2025, 6, 16, 7, 0, tzinfo=NY), ledger=L, src=src)
    assert out["H5"]["events"] == 1 and out["H5"]["added"] == 1
    t = L.trades("H5")[0]
    assert (t["ticker"], t["signal_date"], t["status"], t["late_decision"]) == ("ABC", "2025-06-13", "PENDING", 0)

    runner.run_shadow_daily(now=datetime(2025, 6, 17, 7, 0, tzinfo=NY), ledger=L, src=src)
    t = L.trades("H5")[0]
    assert t["status"] == "OPEN" and t["entry_date"] == "2025-06-16"
    assert t["stop"] == pytest.approx(t["entry_price"] - 2.5 * t["atr"], rel=1e-6)

    runner.run_shadow_daily(now=datetime(2025, 7, 25, 7, 0, tzinfo=NY), ledger=L, src=src)
    t = L.trades("H5")[0]
    assert t["status"] == "CLOSED" and t["exit_reason"] == "TIME" and t["bars"] == 20
    assert t["net_pct"] == pytest.approx(t["ret_pct"] - 0.5, abs=1e-6)
    assert t["iwm_ret"] is not None
    rep = L.get_meta("report")
    assert rep["strategies"]["H5"]["closed"] == 1
    assert rep["strategies"]["H5"]["gate"]["status"] == "TOPLANIYOR"


def test_h5_late_decision_flag(tmp_path):
    L, src = ShadowLedger(str(tmp_path / "s.db")), FakeSrc()
    runner.run_shadow_daily(now=datetime(2025, 6, 16, 11, 0, tzinfo=NY), ledger=L, src=src)  # açılıştan sonra
    assert L.trades("H5")[0]["late_decision"] == 1


def test_h4_cluster_recorded_with_warmup_and_universe(tmp_path):
    L, src = ShadowLedger(str(tmp_path / "s.db")), FakeSrc()
    runner.run_shadow_daily(now=datetime(2025, 6, 16, 7, 0, tzinfo=NY), ledger=L, src=src)
    assert L.get_meta("h4_observation_start") == "2025-06-16"
    src.filings = {
        date(2025, 6, 17): [_buy("a1", "1", "XYZ", date(2025, 6, 17), 60_000),
                            _buy("b1", "7", "NOTLISTED", date(2025, 6, 17), 80_000)],
        date(2025, 6, 18): [_buy("a2", "2", "XYZ", date(2025, 6, 18), 50_000),
                            _buy("b2", "8", "NOTLISTED", date(2025, 6, 18), 80_000)],
    }
    seen = []
    for hour in (7, 8, 9):      # koşu başına 1 gün (SEC hız sınırı); birikim sonraki koşularda erir
        out = runner.run_shadow_daily(now=datetime(2025, 6, 19, hour, 0, tzinfo=NY), ledger=L, src=src)
        seen += [p["day"] for p in out["H4"]["processed"]]
    assert seen == ["2025-06-16", "2025-06-17", "2025-06-18"]
    rows = {t["ticker"]: t for t in L.trades("H4")}
    assert rows["XYZ"]["event_date"] == "2025-06-18" and rows["XYZ"]["status"] in ("PENDING", "OPEN")
    assert rows["XYZ"]["warmup"] == 1                       # pencere gözlem başlangıcından önceye taşıyor
    assert rows["NOTLISTED"]["status"] == "SKIPPED" and rows["NOTLISTED"]["reason"] == "NOT_IN_UNIVERSE"


def test_params_change_blocks_new_signals(tmp_path):
    L, src = ShadowLedger(str(tmp_path / "s.db")), FakeSrc()
    L.set_meta("live_start", "2025-06-13")
    L.set_meta("params_sha256", "eski-kurallar")
    out = runner.run_shadow_daily(now=datetime(2025, 6, 16, 7, 0, tzinfo=NY), ledger=L, src=src)
    assert out["error"] == "PARAMS_CHANGED_WITHOUT_PREREGISTRATION"
    assert L.trades() == []


def test_shadow_api_reads_report(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from api.routers import shadow as shadow_router

    db = str(tmp_path / "s.db")
    L, src = ShadowLedger(db), FakeSrc()
    runner.run_shadow_daily(now=datetime(2025, 6, 16, 7, 0, tzinfo=NY), ledger=L, src=src)
    monkeypatch.setattr("swing_trader.shadow.ledger.ShadowLedger.__init__",
                        lambda self, db_path=None: (setattr(self, "_path", db), setattr(self, "_pg", False), None)[-1])
    app = FastAPI()
    app.include_router(shadow_router.router)
    c = TestClient(app)
    r = c.get("/api/shadow")
    assert r.status_code == 200 and r.json()["trades"][0]["ticker"] == "ABC"
    assert r.json()["report"]["strategies"]["H5"]["gate"]["status"] == "TOPLANIYOR"
    monkeypatch.delenv("CRON_SECRET", raising=False)
    assert c.post("/api/shadow/daily-run").status_code == 503
    monkeypatch.setenv("CRON_SECRET", "s3")
    assert c.post("/api/shadow/daily-run", headers={"X-Cron-Secret": "x"}).status_code == 401


def test_lagging_latest_bar_keeps_trade_pending(tmp_path):
    """Son seansın barı yfinance'ta henüz yoksa giriş kalıcı ATLANMAZ, PENDING kalır."""
    L, src = ShadowLedger(str(tmp_path / "s.db")), FakeSrc()
    runner.run_shadow_daily(now=datetime(2025, 6, 16, 7, 0, tzinfo=NY), ledger=L, src=src)
    b = src.bars["ABC"]
    src.bars["ABC"] = b[b.Date != pd.Timestamp("2025-06-16")]        # giriş günü barı gecikti
    runner.run_shadow_daily(now=datetime(2025, 6, 17, 7, 0, tzinfo=NY), ledger=L, src=src)
    assert L.trades("H5")[0]["status"] == "PENDING"
    src.bars["ABC"] = b                                                # bar geldi
    runner.run_shadow_daily(now=datetime(2025, 6, 18, 7, 0, tzinfo=NY), ledger=L, src=src)
    assert L.trades("H5")[0]["status"] == "OPEN"


def test_h6_lifecycle_fixed_hold_and_champion(tmp_path):
    """Ek F: canlı VCE isabeti → PENDING → t+1 açılışta OPEN → 8. seans kapanışında CLOSED (stop yok)."""
    L, src = ShadowLedger(str(tmp_path / "s.db")), FakeSrc()
    src.vce = {date(2025, 6, 13): [("XYZ", 9e7), ("ABC", 5e7)]}
    src.champion = [dict(id=1, ticker="CLN", entry_date="2025-06-16", realized_pnl_pct=2.0),
                    dict(id=2, ticker="DIL", entry_date="2025-06-16", realized_pnl_pct=-1.0)]
    out = runner.run_shadow_daily(now=datetime(2025, 6, 16, 7, 0, tzinfo=NY), ledger=L, src=src)
    assert out["H6"]["added"] == 2 and L.get_meta("h6_live_start") == "2025-06-13"
    assert L.get_meta("params_h6_sha256") == rules.PARAMS_H6_SHA256
    t = {r["ticker"]: r for r in L.trades("H6")}
    assert t["XYZ"]["status"] == "PENDING" and t["XYZ"]["late_decision"] == 0 and t["XYZ"]["key"] == 9e7
    runner.run_shadow_daily(now=datetime(2025, 6, 17, 7, 0, tzinfo=NY), ledger=L, src=src)
    t = L.trades("H6")[0]
    assert t["status"] == "OPEN" and t["entry_date"] == "2025-06-16" and t["stop"] is None
    runner.run_shadow_daily(now=datetime(2025, 6, 30, 7, 0, tzinfo=NY), ledger=L, src=src)
    t = {r["ticker"]: r for r in L.trades("H6")}["XYZ"]
    assert t["status"] == "CLOSED" and t["exit_reason"] == "TIME" and t["bars"] == 8
    assert t["exit_date"] == "2025-06-26"     # 16,17,18,20,23,24,25,26 Haz = 8 seans (19 Haz tatil)
    rep = L.get_meta("report")
    assert rep["strategies"]["H6"]["closed"] == 2 and rep["strategies"]["H6"]["gate"]["need_closed"] == 100
    assert rep["champion"]["closed"] == 2 and rep["champion"]["net_mean"] == pytest.approx(0.0)
    split = rep["champion"]["dilution_split"]                    # Ek H ileri ölçümü
    assert split["dilution"] == dict(closed=1, net_mean=-1.5) and split["clean"] == dict(closed=1, net_mean=1.5)
    assert L.get_meta("champion_dilution")["2"][0]["form"] == "424B5"
    assert rep["params_sha256"] == rules.PARAMS_SHA256          # H4/H5 kilidi etkilenmedi


def test_h6_params_change_blocks_only_h6(tmp_path):
    L, src = ShadowLedger(str(tmp_path / "s.db")), FakeSrc()
    L.set_meta("params_h6_sha256", "eski-h6")
    src.vce = {date(2025, 6, 13): [("XYZ", 9e7)]}
    out = runner.run_shadow_daily(now=datetime(2025, 6, 16, 7, 0, tzinfo=NY), ledger=L, src=src)
    assert out["H6"]["error"] == "H6_PARAMS_CHANGED_WITHOUT_PREREGISTRATION"
    assert L.trades("H6") == [] and out["H5"]["added"] == 1     # H5 normal çalışmaya devam


def test_sec_dilution_window_cache_and_holidays(monkeypatch):
    """Son 30 gün; geçmiş gün önbelleğe alınır, dünün dosyası alınmaz; 404 (tatil) boş sayılır."""
    import json
    from urllib.error import HTTPError
    from swing_trader.data import sec_filings as sf
    monkeypatch.setattr(sf, "_days", {})
    monkeypatch.setattr(sf, "_tickers", {"at": 0.0, "map": {}})
    calls = []
    idx = "\n".join([
        "Form Type   Company Name   CIK   Date Filed   File Name",
        "424B5       ACME CORP      123   20251103     edgar/data/123/0001-25-000001.txt",
        "424B5/A     ACME CORP      123   20251103     edgar/data/123/0001-25-000002.txt",
        "10-Q        OTHER INC      456   20251103     edgar/data/456/0001-25-000003.txt",
    ])

    def fake_get(url):
        calls.append(url)
        if url.endswith("company_tickers.json"):
            return json.dumps({"0": {"cik_str": 123, "ticker": "ACME"}, "1": {"cik_str": 456, "ticker": "OTH"}}).encode()
        if "form.20251103.idx" in url:
            return idx.encode()
        raise HTTPError(url, 404, "nf", None, None)
    monkeypatch.setattr(sf, "_get", fake_get)
    got = sf.recent_dilution(["ACME", "OTH", "NOPE"], date(2025, 11, 20), today=date(2025, 11, 21))
    assert got == {"ACME": [dict(form="424B5", date="2025-11-03")]}      # /A ve 10-Q sayılmaz
    assert date(2025, 11, 3) in sf._days and date(2025, 11, 20) not in sf._days
    n = len(calls)
    sf.recent_dilution(["ACME"], date(2025, 11, 20), today=date(2025, 11, 21))
    assert len(calls) - n == 1                                           # yalnız önbelleksiz son gün
    assert sf.recent_dilution(["ACME"], date(2025, 12, 20), today=date(2025, 12, 22)) == {}   # pencere dışı


def test_sec_missing_file_403_is_treated_as_missing(monkeypatch):
    """SEC tatilinde günlük indeks yok → S3 AccessDenied 403; 404 sayılmalı, gerçek 403 sayılmamalı."""
    import io
    from urllib.error import HTTPError
    from swing_trader.shadow import sources as S
    monkeypatch.setattr(S.time, "sleep", lambda s: None)

    def fake(body):
        def _open(req, timeout=30):
            raise HTTPError(req.full_url, 403, "Forbidden", {}, io.BytesIO(body))
        return _open
    import gzip
    denied = b'<?xml version="1.0"?><Error><Code>AccessDenied</Code></Error>'
    for body in (denied, gzip.compress(denied)):                 # SEC gerçekte gzip'li gönderiyor
        monkeypatch.setattr(S, "urlopen", fake(body))
        with pytest.raises(S.SecIndexMissing):
            S.form4_index(date(2026, 11, 11))
    monkeypatch.setattr(S, "urlopen", fake(b"<html>Request Rate Threshold Exceeded</html>"))
    with pytest.raises(HTTPError) as e:
        S._sec_get("https://www.sec.gov/x", retries=2)
    assert e.value.code == 403                                   # gerçek engel sessizce yutulmaz


@pytest.mark.parametrize("regime,expect", [("BULL", ["PENDING", "PENDING"]),
                                           ("BEAR", ["SKIPPED", "SKIPPED"]),
                                           ("CAUTION", ["PENDING", "SKIPPED"])])
def test_h6s_small_cap_regime_brake(tmp_path, monkeypatch, regime, expect):
    """Ek J2: H6 isabetleri IWM rejimine göre: BEAR giriş yok, CAUTION en çok 1 açık pozisyon."""
    L, src = ShadowLedger(str(tmp_path / "s.db")), FakeSrc()
    src.vce = {date(2025, 6, 13): [("XYZ", 9e7), ("ABC", 5e7)]}
    monkeypatch.setattr(runner, "_small_cap_regime", lambda s, asof: {"regime": regime})
    out = runner.run_shadow_daily(now=datetime(2025, 6, 16, 7, 0, tzinfo=NY), ledger=L, src=src)
    rows = sorted(L.trades("H6S"), key=lambda t: -t["key"])           # dolar hacim sırası
    assert [r["status"] for r in rows] == expect and out["H6S"]["regime"] == regime
    assert L.get_meta("params_h6s_sha256") == rules.PARAMS_H6S_SHA256
    assert len(L.trades("H6")) == 2                                   # H6 frenden etkilenmez
    if regime == "BULL":
        runner.run_shadow_daily(now=datetime(2025, 6, 17, 7, 0, tzinfo=NY), ledger=L, src=src)
        t = L.trades("H6S")[0]
        assert t["status"] == "OPEN" and t["stop"] == pytest.approx(t["entry_price"] - 2.5 * t["atr"], rel=1e-6)
        assert "H6S" in L.get_meta("report")["strategies"]


def test_h6s_defers_when_iwm_bar_missing(tmp_path):
    L, src = ShadowLedger(str(tmp_path / "s.db")), FakeSrc()
    src.vce = {date(2025, 6, 13): [("XYZ", 9e7)]}
    b = src.bars["IWM"]
    src.bars["IWM"] = b[b.Date < pd.Timestamp("2025-06-13")]          # son seansın IWM barı gecikti
    out = runner.run_shadow_daily(now=datetime(2025, 6, 16, 7, 0, tzinfo=NY), ledger=L, src=src)
    assert out["H6S"]["deferred"] == "IWM_BAR_MISSING" and L.trades("H6S") == []


@pytest.mark.parametrize("regime,expect", [("BULL", ["PENDING", "PENDING"]),
                                           ("BEAR", ["SKIPPED", "SKIPPED"]),
                                           ("CAUTION", ["PENDING", "SKIPPED"])])
def test_h6sr_mirrors_h6s_entries_and_brake(tmp_path, monkeypatch, regime, expect):
    """Ek Q: H6SR aynı isabetleri aynı frenle kendi defterine yazar; H6S defteri ve kilidi değişmez."""
    L, src = ShadowLedger(str(tmp_path / "s.db")), FakeSrc()
    src.vce = {date(2025, 6, 13): [("XYZ", 9e7), ("ABC", 5e7)]}
    monkeypatch.setattr(runner, "_small_cap_regime", lambda s, asof: {"regime": regime})
    out = runner.run_shadow_daily(now=datetime(2025, 6, 16, 7, 0, tzinfo=NY), ledger=L, src=src)
    rows = sorted(L.trades("H6SR"), key=lambda t: -t["key"])
    assert [r["status"] for r in rows] == expect and out["H6SR"]["regime"] == regime
    assert [r["status"] for r in sorted(L.trades("H6S"), key=lambda t: -t["key"])] == expect
    assert L.get_meta("params_h6sr_sha256") == rules.PARAMS_H6SR_SHA256
    assert L.get_meta("params_h6s_sha256") == rules.PARAMS_H6S_SHA256
    if regime == "BULL":
        for day in range(17, 31):                                     # ~10 seans sonra H6S kapanır, H6SR sürer
            runner.run_shadow_daily(now=datetime(2025, 6, day, 7, 0, tzinfo=NY), ledger=L, src=src)
        s = {t["ticker"]: t for t in L.trades("H6S")}
        r = {t["ticker"]: t for t in L.trades("H6SR")}
        assert s["XYZ"]["status"] == "CLOSED" and s["XYZ"]["exit_reason"] == "TIME"
        assert r["XYZ"]["status"] == "OPEN" and r["XYZ"]["bars"] > 8   # yükselen seride kazanan koşuyor
        rep = L.get_meta("report")["strategies"]
        assert {"H6S", "H6SR"} <= set(rep) and rep["H6SR"]["gate"]["need_closed"] == 100


# ── Koşu sağlığı + "gerekirse koş" (yedek tetikleyiciler; 2026-11-24) ────────────────────────

def _at(day, hour, minute=0):
    return datetime(2025, 6, day, hour, minute, tzinfo=NY)


def test_health_never_ran_is_waiting_not_overdue(tmp_path):
    h = runner.run_health(ShadowLedger(str(tmp_path / "s.db")), _at(16, 7))
    assert h["issues"] == ["NEVER_RAN"] and h["complete"] is False and h["overdue_sessions"] is None
    assert h["expected_asof"] == "2025-06-13" and h["next_deadline"] == "2025-06-16T13:30:00Z"


def test_clean_on_time_run_is_complete_and_if_needed_skips_without_touching_last_run(tmp_path):
    L, src = ShadowLedger(str(tmp_path / "s.db")), FakeSrc()
    first = runner.run_shadow_daily(now=_at(16, 0, 15), ledger=L, src=src)
    h = runner.run_health(L, _at(16, 1, 15))
    assert h == dict(h, expected_asof="2025-06-13", last_asof="2025-06-13", complete=True,
                     on_time=True, overdue_sessions=0, issues=[])
    out = runner.run_shadow_daily(now=_at(16, 1, 15), ledger=L, src=src, if_needed=True)
    assert out["skipped"] == "ALREADY_COMPLETE" and out["asof"] == "2025-06-13"
    assert L.get_meta("last_run")["decided_at"] == first["decided_at"]      # gerçek koşu kalır
    # elle (if_needed=False) her zaman koşar
    again = runner.run_shadow_daily(now=_at(16, 2, 15), ledger=L, src=src)
    assert "skipped" not in again and L.get_meta("last_run")["decided_at"] == again["decided_at"]


@pytest.mark.parametrize("patch,issue", [
    (dict(H6=dict(error="UNIVERSE_UNAVAILABLE", universe_source="static_fallback")), "H6: UNIVERSE_UNAVAILABLE"),
    (dict(H6S=dict(hits=2, deferred="IWM_BAR_MISSING")), "H6S: IWM_BAR_MISSING"),
    (dict(H6=dict(universe=900, fetched=880, current_bar=0, vce=0, hits=0, added=0)), "H6: NO_CURRENT_BARS"),
    (dict(H4=dict(pending_days=["2025-06-11", "2025-06-12"], processed=[dict(day="2025-06-11")])), "H4: BACKLOG"),
    (dict(universe_error="snapshot down"), "universe_error: snapshot down"),
])
def test_incomplete_run_is_retried_by_backups(tmp_path, patch, issue):
    L, src = ShadowLedger(str(tmp_path / "s.db")), FakeSrc()
    runner.run_shadow_daily(now=_at(16, 0, 15), ledger=L, src=src)
    lr = L.get_meta("last_run")
    lr.update(patch)
    L.set_meta("last_run", lr)
    h = runner.run_health(L, _at(16, 1, 15))
    assert h["complete"] is False and issue in h["issues"]
    out = runner.run_shadow_daily(now=_at(16, 1, 15), ledger=L, src=src, if_needed=True)
    assert "skipped" not in out and runner.run_health(L, _at(16, 1, 20))["complete"] is True


def test_missing_strategy_block_counts_as_incomplete(tmp_path):
    L, src = ShadowLedger(str(tmp_path / "s.db")), FakeSrc()
    runner.run_shadow_daily(now=_at(16, 0, 15), ledger=L, src=src)
    lr = L.get_meta("last_run")
    del lr["H6SR"]                                      # ör. eski sürümün koşusu
    L.set_meta("last_run", lr)
    assert "H6SR: MISSING" in runner.run_health(L, _at(16, 1))["issues"]


def test_overdue_counts_only_sessions_whose_entry_open_has_passed(tmp_path):
    L, src = ShadowLedger(str(tmp_path / "s.db")), FakeSrc()
    runner.run_shadow_daily(now=_at(16, 0, 15), ledger=L, src=src)          # Cuma 13'ü için
    # Salı 07:00 ET: Pazartesi'nin kararı için son an Salı 09:30 → henüz kaçırılmadı
    h = runner.run_health(L, _at(17, 7))
    assert (h["expected_asof"], h["overdue_sessions"], h["complete"]) == ("2025-06-16", 0, False)
    # Çarşamba 10:00 ET: Pazartesi (16) ve Salı (17) kararlarının son anı geçti → 2 seans kaçırıldı
    h = runner.run_health(L, _at(18, 10))
    assert (h["expected_asof"], h["overdue_sessions"]) == ("2025-06-17", 2)


def test_late_run_is_complete_but_not_on_time(tmp_path):
    L, src = ShadowLedger(str(tmp_path / "s.db")), FakeSrc()
    runner.run_shadow_daily(now=_at(16, 11), ledger=L, src=src)             # açılıştan sonra
    h = runner.run_health(L, _at(16, 12))
    assert h["complete"] is True and h["on_time"] is False


def test_shadow_api_exposes_health_and_forwards_if_needed(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from api.routers import shadow as shadow_router

    db = str(tmp_path / "s.db")
    runner.run_shadow_daily(now=_at(16, 0, 15), ledger=ShadowLedger(db), src=FakeSrc())
    monkeypatch.setattr("swing_trader.shadow.ledger.ShadowLedger.__init__",
                        lambda self, db_path=None: (setattr(self, "_path", db), setattr(self, "_pg", False), None)[-1])
    seen = []
    monkeypatch.setattr(runner, "run_shadow_daily", lambda **kw: seen.append(kw) or {"ok": True})
    monkeypatch.setenv("CRON_SECRET", "s3")
    c = TestClient((lambda a: (a.include_router(shadow_router.router), a)[1])(FastAPI()))
    h = c.get("/api/shadow").json()["health"]
    assert h["last_asof"] == "2025-06-13" and set(h) >= {"complete", "overdue_sessions", "next_deadline", "issues"}
    assert c.post("/api/shadow/daily-run?if_needed=true", headers={"X-Cron-Secret": "s3"}).status_code == 200
    assert c.post("/api/shadow/daily-run", headers={"X-Cron-Secret": "s3"}).status_code == 200
    assert seen == [dict(if_needed=True), dict(if_needed=False)]


# ── EDGAR tatili + yedek koşunun ilk karar zamanını ezmemesi (2026-11-28) ──────────────────────

def test_h4_skips_sec_holiday_instead_of_reporting_backlog(tmp_path):
    """4 Temmuz (federal tatil, borsa da kapalı): indeks hiç gelmez → beklenmez, BACKLOG yok."""
    L, src = ShadowLedger(str(tmp_path / "s.db")), FakeSrc()
    fetched = []
    real = src.fetch_form4_filings

    def fetch(day):
        fetched.append(day)
        if day == date(2025, 7, 4):
            raise src.SecIndexMissing(str(day))
        return real(day)
    src.fetch_form4_filings = fetch
    runner.run_shadow_daily(now=datetime(2025, 7, 3, 7, 0, tzinfo=NY), ledger=L, src=src)   # gözlem başlangıcı
    out = runner.run_shadow_daily(now=datetime(2025, 7, 7, 7, 0, tzinfo=NY), ledger=L, src=src)
    assert out["H4"]["pending_days"] == ["2025-07-03"] and date(2025, 7, 4) not in fetched
    h = runner.run_health(L, datetime(2025, 7, 7, 7, 5, tzinfo=NY))
    assert "H4: BACKLOG" not in h["issues"] and h["complete"] is True and h["on_time"] is True


def test_sec_closed_matches_federal_not_market_holidays():
    assert runner._sec_closed(date(2026, 11, 26))          # Şükran Günü: borsa + EDGAR kapalı
    assert runner._sec_closed(date(2026, 11, 11))          # Gaziler Günü: borsa açık, EDGAR kapalı
    assert not runner._sec_closed(date(2026, 4, 3))        # Kutsal Cuma: borsa kapalı, EDGAR açık
    assert not runner._sec_closed(date(2026, 11, 27))


def test_backup_rerun_keeps_first_decision_time(tmp_path):
    """Açılıştan önce koşulmuş seans, açılıştan sonraki yedek koşuyla 'GEÇ' görünmemeli."""
    L, src = ShadowLedger(str(tmp_path / "s.db")), FakeSrc()
    first = runner.run_shadow_daily(now=_at(16, 7), ledger=L, src=src)
    lr = L.get_meta("last_run")
    lr.update(H4=dict(pending_days=["2025-06-12", "2025-06-13"], processed=[dict(day="2025-06-12")]))
    L.set_meta("last_run", lr)
    again = runner.run_shadow_daily(now=_at(16, 10), ledger=L, src=src, if_needed=True)
    assert "skipped" not in again and again["first_decided_at"] == first["decided_at"] != again["decided_at"]
    h = runner.run_health(L, _at(16, 10, 5))
    assert h["complete"] is True and h["on_time"] is True and h["first_decided_at"] == first["decided_at"]
    # ertesi seans yeni bir ilk karar zamanı başlatır
    nxt = runner.run_shadow_daily(now=_at(17, 7), ledger=L, src=src)
    assert nxt["first_decided_at"] == nxt["decided_at"]


def test_backup_rerun_that_writes_late_decisions_is_not_on_time(tmp_path):
    """İlk koşu evren hatasıyla H5'i atladıysa, açılıştan sonra yazılan H5 kararı seansı GEÇ yapar."""
    L, src = ShadowLedger(str(tmp_path / "s.db")), FakeSrc()
    ok = src.candidate_universe
    src.candidate_universe = lambda: (_ for _ in ()).throw(RuntimeError("snapshot down"))
    runner.run_shadow_daily(now=_at(16, 7), ledger=L, src=src)
    assert L.trades("H5") == []
    src.candidate_universe = ok
    runner.run_shadow_daily(now=_at(16, 11), ledger=L, src=src, if_needed=True)
    assert L.trades("H5")[0]["late_decision"] == 1
    h = runner.run_health(L, _at(16, 11, 5))
    assert h["complete"] is True and h["on_time"] is False
