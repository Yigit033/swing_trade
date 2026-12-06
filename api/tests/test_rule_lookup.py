"""Hisse Sorgula — bir hisseyi gölgedeki 12 kurala sorma (api/rule_lookup). Yalnız okur; ağ yok (saf ``evaluate``)."""
from datetime import date, timedelta

import numpy as np
import pandas as pd

from api import rule_lookup as rl
from swing_trader.shadow import rules
from swing_trader.small_cap.signals import SmallCapSignals
from swing_trader.utils.market_calendar import is_trading_day

ASOF = date(2026, 12, 4)
GROW = dict(known=True, ok=True, quarter_end="2026-09-30", sales_growth_pct=41.0, ni=5e7, ni_prev=2e7)


def _bars(kind: str, n: int = 300) -> pd.DataFrame:
    """Son barı ASOF olan sentetik günlük seri. kind: 'breakout' (sıkışma + hacimli kırılım), 'thrust'
    (sıkışmasız +%12 hacimli sıçrama), 'flat' (sinyal yok)."""
    days, d = [], ASOF
    while len(days) < n:
        if is_trading_day(d):
            days.append(d)
        d -= timedelta(days=1)
    days.reverse()
    close = np.full(n, 50.0)
    rng = np.full(n, 2.0)
    vol = np.full(n, 2_000_000.0)
    if kind == "breakout":
        rng[-9:-1] = 0.4                     # sekiz dar gün: sıkışma
        close[-1], rng[-1], vol[-1] = 53.0, 1.5, 6_000_000.0
    elif kind == "thrust":
        close[-1], rng[-1], vol[-1] = 56.0, 3.0, 12_000_000.0
    high, low = close + rng / 2, close - rng / 2
    if kind in ("breakout", "thrust"):
        high[-1], low[-1] = close[-1] + 0.2, close[-1] - rng[-1]
    return pd.DataFrame(dict(Date=pd.to_datetime(days), Open=close - 0.1, High=high, Low=low, Close=close, Volume=vol))


def _run(kind, shares=100e6, growth=GROW, spy="BULL", iwm="BULL", earnings=(), old=dict(ok=True, failed=None), ledger=()):
    out = rl.evaluate("TST", ASOF, _bars(kind), shares, growth, spy, iwm, list(earnings) if earnings is not None else None,
                      old, list(ledger))
    return out, {r["code"]: r for r in out["rules"]}


def test_synthetic_series_trigger_the_real_rule_functions():
    live = _bars("breakout").tail(rl.LIVE_BARS).reset_index(drop=True)
    assert SmallCapSignals().check_vce_breakout(live)[0] and not rules.check_thrust(live)
    live = _bars("thrust").tail(rl.LIVE_BARS).reset_index(drop=True)
    assert rules.check_thrust(live) and not SmallCapSignals().check_vce_breakout(live)[0]
    live = _bars("flat").tail(rl.LIVE_BARS).reset_index(drop=True)
    assert not rules.check_thrust(live) and not SmallCapSignals().check_vce_breakout(live)[0]


def test_big_growing_breakout_in_bull_market_is_a_buy_for_the_breakout_rules():
    out, r = _run("breakout")                                   # 100 mln hisse × 53 $ = 5.3 milyar $
    assert [x["code"] for x in out["rules"]] == list(rl.ORDER)
    assert out["buys"] == ["GRW", "GRWA", "H6", "H6S", "H6SR"]
    assert r["THR"]["verdict"] == "NO" and r["SML"]["verdict"] == "NO"          # sıçrama değil; küçük değil
    assert "51.50" in r["GRW"]["note"]                                           # stop tabanı: bugünün en düşüğü
    assert out["close"] == 53.0 and out["cap"] == 5.3e9 and out["bar_date"] == ASOF.isoformat()


def test_market_condition_blocks_main_rule_but_not_its_no_condition_rival():
    out, r = _run("breakout", spy="CAUTION", iwm="BEAR")
    assert r["GRW"]["verdict"] == "NO" and r["GRWA"]["verdict"] == "BUY"
    assert [s["ok"] for s in r["GRW"]["steps"]] == [True, True, True, False]
    assert r["H6"]["verdict"] == "BUY" and r["H6S"]["verdict"] == "NO" and r["H6SR"]["verdict"] == "NO"


def test_growth_failure_and_unknown_growth_are_told_apart():
    _, r = _run("breakout", growth=dict(known=True, ok=False, quarter_end="2026-09-30", sales_growth_pct=8.0))
    assert r["GRW"]["verdict"] == "NO" and "%+8.0" in r["GRW"]["steps"][2]["detail"]
    _, r = _run("breakout", growth=dict(known=False, ok=False))
    assert r["GRW"]["verdict"] == "NO" and r["GRW"]["steps"][2]["ok"] is False
    _, r = _run("breakout", growth=None)                                         # SEC'e ulaşılamadı → bilinmiyor
    assert r["GRW"]["verdict"] == "UNKNOWN" and r["GRW"]["steps"][2]["ok"] is None
    assert r["H6"]["verdict"] == "BUY"                                           # büyümeye bakmayan kural etkilenmez


def test_small_company_goes_to_small_rule_and_thrust_to_thrust_rule():
    out, r = _run("breakout", shares=12e6)                                       # 12 mln × 53 = 636 milyon $
    assert r["SML"]["verdict"] == "BUY" and r["GRW"]["verdict"] == "NO" and r["GRW"]["steps"][0]["ok"] is False
    out, r = _run("thrust")
    assert out["buys"] == ["THR"] and r["GRW"]["verdict"] == "NO" and r["H6"]["verdict"] == "NO"
    out, r = _run("flat")
    assert out["buys"] == [] and all(r[k]["verdict"] == "NO" for k in ("GRW", "GRWA", "THR", "SML", "H6"))


def test_unknown_share_count_is_unknown_not_a_rejection():
    _, r = _run("breakout", shares=None)
    assert r["GRW"]["steps"][0]["ok"] is None and r["GRW"]["verdict"] == "UNKNOWN"


def test_old_rule_filters_gate_the_plain_breakout_family():
    _, r = _run("breakout", old=dict(ok=False, failed="market_cap"))
    assert r["H6"]["verdict"] == "NO" and "10 milyar" in r["H6"]["steps"][0]["detail"]
    _, r = _run("breakout", old=None)
    assert r["H6"]["verdict"] == "UNKNOWN"


def test_earnings_surprise_buy_today_past_and_missing():
    today = [dict(ts=f"{ASOF.isoformat()}T07:00:00-05:00", est=1.0, rep=1.3, surprise=30.0)]    # açılıştan önce → tepki günü ASOF
    _, r = _run("breakout", earnings=today)
    assert r["H5"]["verdict"] == "BUY" and [s["ok"] for s in r["H5"]["steps"]] == [True, True, True]
    _, r = _run("flat", earnings=today)                                          # tepki günü yükselmedi
    assert r["H5"]["verdict"] == "NO" and r["H5"]["steps"][1]["ok"] is False
    weak = [dict(today[0], rep=1.02, surprise=2.0)]
    _, r = _run("breakout", earnings=weak)
    assert r["H5"]["verdict"] == "NO" and r["H5"]["steps"][0]["ok"] is False
    _, r = _run("breakout", earnings=[dict(ts=f"{ASOF.isoformat()}T07:00:00-05:00", est=1.0, rep=None, surprise=None)])
    assert r["H5"]["verdict"] == "NO"                                            # henüz açıklanmamış
    _, r = _run("breakout", earnings=None)
    assert r["H5"]["verdict"] == "UNKNOWN"


def test_past_earnings_signal_is_reported_as_past_not_as_a_buy():
    bars = _bars("flat")
    day = pd.Timestamp(bars["Date"].iloc[-4]).date()
    bars.loc[bars.index[-4]:, "Close"] = 54.0                                    # tepki günü yükseldi, sonra yatay
    out = rl.evaluate("TST", ASOF, bars, 100e6, GROW, "BULL", "BULL",
                      [dict(ts=f"{day.isoformat()}T07:00:00-05:00", est=1.0, rep=1.4, surprise=40.0)], dict(ok=True), [])
    h5 = {r["code"]: r for r in out["rules"]}["H5"]
    assert h5["verdict"] == "PAST" and day.isoformat() in h5["note"] and "H5" not in out["buys"]


def test_insider_rule_reads_the_ledger_instead_of_guessing():
    _, r = _run("flat")
    assert r["H4"]["verdict"] == "INFO" and r["H4"]["steps"][0]["ok"] is None
    row = dict(strategy="H4", ticker="TST", signal_date="2026-12-04", status="PENDING", key=250000.0)
    out, r = _run("flat", ledger=[row])
    assert r["H4"]["verdict"] == "BUY" and "250K" in r["H4"]["steps"][0]["detail"] and out["buys"] == ["H4"]
    _, r = _run("flat", ledger=[dict(row, status="SKIPPED", reason="NOT_IN_POOL")])
    assert r["H4"]["verdict"] == "NO"
    out, r = _run("flat", ledger=[dict(row, status="OPEN", entry_date="2026-12-03")])
    assert r["H4"]["verdict"] == "PAST" and out["ledger"][0]["strategy"] == "H4"


def test_rotation_rule_only_reports_candidacy():
    _, r = _run("breakout", shares=400e6)                                        # 21 milyar $, ortalamanın üstünde
    assert r["MOM"]["verdict"] == "INFO" and all(s["ok"] for s in r["MOM"]["steps"]) and "ilk 10" in r["MOM"]["note"]
    _, r = _run("breakout")                                                      # 5.3 milyar $: dev değil
    assert r["MOM"]["verdict"] == "NO" and r["MOM"]["steps"][0]["ok"] is False


def test_recent_past_breakout_is_mentioned_but_never_a_buy():
    bars = _bars("breakout")
    extra = bars.iloc[[-1]].copy()                                               # kırılımdan sonra sakin bir gün ekle
    nxt = ASOF + timedelta(days=3)                                               # 7 Aralık Pazartesi
    extra["Date"], extra["Close"], extra["High"], extra["Low"], extra["Volume"] = pd.Timestamp(nxt), 52.8, 53.2, 52.4, 2_000_000.0
    out = rl.evaluate("TST", nxt, pd.concat([bars, extra], ignore_index=True), 100e6, GROW, "BULL", "BULL", [], dict(ok=True), [])
    grw = {r["code"]: r for r in out["rules"]}["GRW"]
    assert grw["verdict"] == "NO" and ASOF.isoformat() in grw["steps"][1]["detail"]
    assert out["past_signals"]["breakout"] == ASOF.isoformat() and out["buys"] == []


def test_lookup_refuses_stale_or_missing_prices(monkeypatch):
    class Src:
        def __init__(self, bars): self.bars = bars
        def fetch_bars(self, tickers, start, end): return {"TST": self.bars} if self.bars is not None else {}
        def shares_outstanding(self, t): return 100e6
        def growth_check(self, t, d): raise RuntimeError("SEC down")
        def earnings_rows(self, t): raise RuntimeError("yahoo down")

    assert "error" in rl.lookup("TST", ASOF, {}, Src(None), None, [])
    stale = _bars("breakout").iloc[:-1]
    assert "beklenen seans" in rl.lookup("TST", ASOF, {}, Src(stale), None, [])["error"]
    out = rl.lookup("TST", ASOF, dict(spy="BULL", iwm="BULL"), Src(_bars("breakout")), None, [dict(ticker="OTHER", strategy="H4")])
    r = {x["code"]: x for x in out["rules"]}                                     # kaynaklar çökse de cevap gelir
    assert r["GRW"]["verdict"] == "UNKNOWN" and r["H5"]["verdict"] == "UNKNOWN" and r["H6"]["verdict"] == "UNKNOWN"
    assert out["ledger"] == []


def test_endpoint_helper_reuses_the_old_rule_filter_result_and_survives_failures(monkeypatch):
    from api.routers import lookup as lk

    assert lk._old_filters(dict(ticker="X", status="error")) is None
    assert lk._old_filters(dict(filter_passed=True, filter_details=dict(filters=dict(price=dict(passed=True))))) == dict(ok=True, failed=None)
    assert lk._old_filters(dict(filter_passed=False, filter_details=dict(
        filters=dict(price=dict(passed=True), market_cap=dict(passed=False))))) == dict(ok=False, failed="market_cap")

    seen = []
    monkeypatch.setattr(rl, "market_context", lambda asof, src: dict(spy="BULL", iwm="BULL"))
    monkeypatch.setattr(rl, "lookup", lambda t, asof, ctx, src, old, rows: seen.append((t, old)) or (1 / 0 if t == "BAD" else dict(ticker=t, buys=[])))
    import swing_trader.shadow.ledger as ledger_mod
    monkeypatch.setattr(ledger_mod, "ShadowLedger", lambda: (_ for _ in ()).throw(RuntimeError("db down")))
    results = [dict(ticker="ok", filter_passed=True, filter_details={}), dict(ticker="BAD", status="error")]
    lk._attach_rule_verdicts(results)
    assert results[0]["rules"] == dict(ticker="OK", buys=[]) and "error" in results[1]["rules"]
    assert seen == [("OK", dict(ok=True, failed=None)), ("BAD", None)]


def _from_closes(closes, last_vol=None):
    """Kapanış dizisinden, son barı ASOF olan seri (Ek AH kuralları 13 aylık geçmişle sorulur)."""
    b = _bars("flat", n=len(closes))
    c = np.asarray(closes, dtype=float)
    pc = np.r_[c[0], c[:-1]]
    b["Close"], b["Open"] = c, pc
    b["High"], b["Low"] = np.maximum(c, pc) * 1.002, np.minimum(c, pc) * 0.998
    b["Volume"] = 2_000_000.0
    if last_vol:
        b.loc[b.index[-1], "Volume"] = last_vol
    return b


def _ask(bars, shares, spy="BULL"):
    out = rl.evaluate("TST", ASOF, bars, shares, GROW, spy, "BULL", [], dict(ok=True, failed=None), [])
    return out, {r["code"]: r for r in out["rules"]}


def test_pullback_reversal_is_a_buy_only_for_a_growing_company_in_a_rising_market():
    up = 20 * 1.004 ** np.arange(295)
    down = up[-1] * np.cumprod([0.975] * 4)                                      # dört gün geri çekilme
    pull = np.r_[up, down, down[-1] * 1.04]                                      # hacimli dönüş günü
    out, r = _ask(_from_closes(pull, last_vol=4e6), 100e6)
    assert r["PBK"]["verdict"] == "BUY" and out["buys"] == ["PBK"] and [s["ok"] for s in r["PBK"]["steps"]] == [True] * 4
    assert "dünkü en yükseğin" in r["PBK"]["steps"][1]["detail"] and r["GRW"]["verdict"] == "NO"
    _, r = _ask(_from_closes(pull, last_vol=4e6), 100e6, spy="CAUTION")
    assert r["PBK"]["verdict"] == "NO" and r["PBK"]["steps"][3]["ok"] is False   # piyasa şartı
    _, r = _ask(_from_closes(pull[:-1]), 100e6)                                  # dönüş günü henüz gelmedi
    assert r["PBK"]["verdict"] == "NO" and "dönüş günü değil" in r["PBK"]["steps"][1]["detail"]
    out, r = _ask(_from_closes(np.r_[pull, pull[-1] * 1.001]), 100e6)            # dönüş dündü → alış günü geçti
    assert r["PBK"]["verdict"] == "NO" and out["past_signals"]["pullback"] == "2026-12-03"
    assert "son 10 seansta sinyal: 2026-12-03" in r["PBK"]["steps"][1]["detail"]
    _, r = _ask(_from_closes(pull[-200:], last_vol=4e6), 100e6)                  # bir yıllık geçmiş yok → bilinmiyor
    assert r["PBK"]["verdict"] == "UNKNOWN" and r["PBK"]["steps"][1]["ok"] is None


def test_panic_dip_is_a_buy_for_a_giant_company_in_any_market_and_expires_the_next_day():
    up = 40 * 1.003 ** np.arange(297)
    dip = np.r_[up, up[-1] * np.cumprod([0.988] * 3)]                            # üç gün sert satış, eğilim yukarı
    out, r = _ask(_from_closes(dip), 500e6, spy="BEAR")                          # ~48 milyar $; piyasa şartı aranmaz
    assert r["DIP"]["verdict"] == "BUY" and "DIP" in out["buys"] and [s["ok"] for s in r["DIP"]["steps"]] == [True] * 4
    assert "2 günlük RSI" in r["DIP"]["steps"][2]["detail"] and "%15" in r["DIP"]["note"]
    _, r = _ask(_from_closes(dip), 10e6)                                         # ~1 milyar $: dev şirket değil
    assert r["DIP"]["verdict"] == "NO" and r["DIP"]["steps"][0]["ok"] is False
    out, r = _ask(_from_closes(np.r_[dip, dip[-1] * 1.02]), 500e6)               # ertesi gün toparladı → sinyal dündü
    assert r["DIP"]["verdict"] == "NO" and out["past_signals"]["dip"] == "2026-12-03"
    assert "son 10 seansta sinyal: 2026-12-03" in r["DIP"]["steps"][2]["detail"]
    _, r = _ask(_from_closes(dip[-150:]), 500e6)                                 # 200 seanslık geçmiş yok
    assert r["DIP"]["verdict"] == "UNKNOWN"
