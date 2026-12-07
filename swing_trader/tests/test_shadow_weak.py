"""Ek AH — gölgede "zayıflığı alan" iki kural: PBK (yükselen eğilimde geri çekilme dönüşü) ve DIP (panik dibi).

Kurallar lab'da ölçülenlerin aynısı olmalı: PBK = lab/wide_rules.pullback_mask (Ek AF), DIP = lab/challengers.h2 +
walk (Ek T). İkisi de geçmiş sınavda KALDI; burada yalnız ileri kayıt tutulur.
"""
import sys
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from swing_trader.shadow import report, rules, runner
from swing_trader.shadow import sources as s
from swing_trader.shadow.ledger import ShadowLedger
from swing_trader.tests.test_shadow_runner import FakeSrc

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lab import challengers as lab_ch  # noqa: E402
from lab import wide_rules  # noqa: E402

NY = ZoneInfo("America/New_York")
ASOF = date(2025, 6, 13)
OK = dict(known=True, ok=True, quarter_end="2025-03-31", sales_growth_pct=40.0)


def _run(L, src, y, m, d, hour=7, **kw):
    return runner.run_shadow_daily(now=datetime(y, m, d, hour, 0, tzinfo=NY), ledger=L, src=src, **kw)


def _ledger(tmp_path):
    return ShadowLedger(str(tmp_path / "s.db"))


# ── Kilit ───────────────────────────────────────────────────────────────────

def test_params_frozen_to_preregistration():
    """Ek AH parametreleri. Değiştirmek yeni ön kayıt gerektirir — hash'i güncellemeden önce PREREGISTRATION.md'ye yaz."""
    p, d = rules.PARAMS_PBK, rules.PARAMS_DIP
    assert (p["pbk_near_high"], p["pbk_drop"], p["pbk_near_sma"], p["pbk_slope"]) == (
        wide_rules.PBK_NEAR_HIGH, wide_rules.PBK_DROP, wide_rules.PBK_NEAR_SMA, wide_rules.PBK_SLOPE) == (0.75, 0.92, 1.03, 10)
    assert (p["cap_min"], p["cost_pct"], p["buy_regime"], p["max_stop"], p["sma"]) == (3e8, 0.50, "BULL", 0.08, 50)
    assert (p["min_closed"], p["min_months"], p["max_months"], p["min_sales_growth"]) == (60, 24, 36, 0.25)
    assert (d["price_min"], d["avgvol63_min"], d["dv20_min"], d["cap_min"]) == (7.0, 300_000, 5e6, 1e10)
    assert all(d[k] == rules.PARAMS_MOM[k] for k in ("price_min", "avgvol63_min", "avgvol63_window", "dv20_min", "cap_min"))
    assert (d["rsi_n"], d["rsi_max"], d["sma_trend"], d["sma_mid"], d["sma_mid_floor"]) == (2, 5.0, 200, 50, 0.95)
    assert (d["exit_sma"], d["max_sessions"], d["stop_frac"], d["buy_regime"]) == (5, 10, 0.85, None)
    assert (d["cost_pct"], d["fee_per_order"], d["frac"], d["min_closed"], d["min_months"], d["max_months"]) == (
        0.10, 1.5, 0.10, 150, 24, 36)
    assert rules.PARAMS_PBK_SHA256 == "76f5aaecace1b85f7585362657418b7f4c324c1b3cbbf56a7856450227f1a266"
    assert rules.PARAMS_DIP_SHA256 == "7e2e7d6a2ad07edec3b169bb565991e59a050178de149655c59be810aa17bd3c"
    assert "PBK" in rules.GRW_FAMILY and "DIP" not in rules.GRW_FAMILY and "DIP" not in rules.EXITS
    # diğer kilitler değişmedi
    assert rules.PARAMS_GRW_SHA256.startswith("ca1d88da") and rules.PARAMS_THR_SHA256.startswith("fc6585c6")
    assert rules.PARAMS_SML_SHA256.startswith("54411008") and rules.PARAMS_MOM_SHA256.startswith("ac313589")
    assert rules.PARAMS_SHA256.startswith("178c293e")
    prereg = (ROOT / "lab/PREREGISTRATION.md").read_text(encoding="utf-8")
    assert "# Ek AH — " in prereg and prereg.index("# Ek AH — ") > prereg.index("# Ek AG sonucu")


def test_finviz_filter_names_exist_in_the_installed_library():
    """Yazım hatası canlıda sessizce boş aday listesi verirdi; adlar kütüphanenin kendi sözlüğünden doğrulanır."""
    from finvizfinance.constants import filter_dict
    for k, v in s.PBK_FINVIZ_FILTERS.items():
        assert v in filter_dict[k]["option"], (k, v)
    assert set(s.PBK_FINVIZ_SAME_DAY_ONLY) <= set(s.PBK_FINVIZ_FILTERS)


# ── Lab paritesi ────────────────────────────────────────────────────────────

def _series(seed, n=700, drift=0.004, selloff=(4, -0.028), bounce=0.045):
    """Yükselen seri + rastgele sert geri çekilmeler ve hacimli dönüş günleri."""
    rng = np.random.default_rng(seed)
    r = rng.normal(drift, 0.012, n)
    v = rng.uniform(4e5, 9e5, n)
    for i in rng.choice(np.arange(270, n - 8, 12), 25, replace=False):
        k = selloff[0]
        r[i:i + k] = selloff[1] * rng.uniform(0.7, 1.3, k)
        r[i + k] = bounce * rng.uniform(0.3, 1.4)
        v[i + k] *= rng.uniform(0.6, 2.5)
    c = 30 * np.exp(np.cumsum(r))
    pc = np.r_[c[0], c[:-1]]
    h = np.maximum(c, pc) * (1 + rng.uniform(0, 0.01, n))
    lo = np.minimum(c, pc) * (1 - rng.uniform(0, 0.01, n))
    return pd.DataFrame(dict(Open=pc, High=h, Low=lo, Close=c, Volume=v))


def test_pullback_trigger_reproduces_the_lab_mask():
    """Canlı ``check_pullback`` (son bar) ↔ lab ``pullback_mask`` (panel): her gün aynı karar, sinyaller dahil."""
    total = 0
    for seed in range(1, 9):
        df = _series(seed)
        mask = wide_rules.pullback_mask({k: df[[k]].rename(columns={k: "X"}) for k in ("High", "Low", "Close", "Volume")})["X"]
        live = [rules.check_pullback(df.iloc[:i + 1]) for i in range(len(df))]
        assert live == [bool(x) for x in mask.fillna(False)]
        total += sum(live)
    assert total >= 5                                                    # test gerçekten sinyal içeriyor
    f = rules.pullback_facts(df.iloc[:100])
    assert f["ok"] is False and f["short_history"]                       # 252 seanstan kısa → karar yok
    bad = df.copy()
    bad.iloc[-100, bad.columns.get_loc("High")] = np.nan                # pencerede NaN → lab'da da False
    assert rules.check_pullback(bad) is False


def test_dip_signal_reproduces_the_lab_rule():
    """Canlı ``check_dip`` ↔ lab h2 maskesi (Close > SMA200, RSI(2) < 5, Close > 0,95 × SMA50), aynı RSI."""
    total = 0
    for seed in (2, 4):
        df = _series(seed, drift=0.002, selloff=(3, -0.015), bounce=0.01)
        C = df[["Close"]].rename(columns={"Close": "X"})
        r2 = lab_ch.rsi_wilder(C, 2)["X"]
        assert np.allclose(rules.rsi_wilder(df["Close"], 2).to_numpy(), r2.to_numpy(), equal_nan=True)
        mask = ((C > C.rolling(200).mean()) & (lab_ch.rsi_wilder(C, 2) < 5) & (C > C.rolling(50).mean() * 0.95))["X"]
        live = [rules.check_dip(df.iloc[:i + 1]) for i in range(len(df))]
        assert live == [bool(x) for x in mask]
        total += sum(live)
    assert total >= 5
    assert rules.dip_facts(df.iloc[:150])["short_history"]


def test_dip_exit_reproduces_the_lab_walk():
    """``dip_plan`` ↔ lab ``walk(stop = giriş × 0,85, 10 seans, kapanış > SMA5)``: aynı çıkış günü, fiyatı ve nedeni."""
    rng = np.random.default_rng(21)
    days = rules.sessions_between(date(2024, 1, 2), date(2025, 3, 31))
    n = len(days)
    r = rng.normal(-0.002, 0.03, n)
    r[rng.choice(n - 15, 12, replace=False)] = -0.22                     # felaket günleri: stop ve boşluk
    r[-12:] = -0.005                                                     # son günler: yavaş düşüş → işlem açık kalır
    c = 50 * np.exp(np.cumsum(r))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.01, n))
    o[-12:] = np.r_[c[0], c[:-1]][-12:]
    h, lo = np.maximum(o, c) * 1.01, np.minimum(o, c) * 0.99
    c[rng.choice(n - 15, 6, replace=False)] = np.nan                     # eksik barlar
    frame = pd.DataFrame(dict(Open=o, High=h, Low=lo, Close=c, Volume=1e6), index=pd.DatetimeIndex(pd.to_datetime(days)))
    arr = tuple(frame[k].to_numpy(dtype=float) for k in ("Open", "High", "Low", "Close"))
    sma5 = frame["Close"].rolling(5).mean().to_numpy()
    seen = set()
    for i in range(10, n - 1):
        ie = i + 1
        plan = rules.dip_plan(frame, days[i])
        if not np.isfinite(arr[0][ie]):
            assert plan == dict(status="SKIPPED", reason="NO_ENTRY_BAR")
            continue
        xi, xp, why = lab_ch.walk(ie, arr, arr[0][ie] * 0.85, 10, close_exit=lambda k: arr[3][k] > sma5[k])
        why = "OPEN" if why == "END_OF_DATA" else why
        assert (plan["exit_reason"], plan["mark_day"], plan["bars"]) == (why, days[xi], xi - i)
        assert plan["mark_price"] == float(xp) and plan["entry_price"] == float(arr[0][ie])
        assert plan["stop"] == 0.85 * plan["entry_price"] and plan["status"] == ("OPEN" if why == "OPEN" else "CLOSED")
        seen.add(why)
    assert seen == {"STOP", "RULE", "TIME", "OPEN"}                      # dört çıkış türü de sınandı
    assert rules.dip_plan(frame, days[-1]) == dict(status="PENDING")
    assert rules.dip_plan(frame, date(2030, 1, 2))["reason"] == "NO_SIGNAL_BAR"


# ── Aday taramaları (sources) ───────────────────────────────────────────────

def _bars(asof, closes, vol=1e6, last_vol=None):
    days = pd.bdate_range(end=pd.Timestamp(asof), periods=len(closes))
    c = np.asarray(closes, dtype=float)
    pc = np.r_[c[0], c[:-1]]
    v = np.full(len(c), float(vol))
    if last_vol:
        v[-1] = last_vol
    return pd.DataFrame(dict(Date=days, Open=pc, High=np.maximum(c, pc) * 1.002, Low=np.minimum(c, pc) * 0.998,
                             Close=c, Volume=v))


def _pullback_closes(n=300):
    up = 20 * 1.004 ** np.arange(n - 5)                                  # yükselen eğilim
    down = up[-1] * np.cumprod([0.975, 0.975, 0.975, 0.975])            # dört gün geri çekilme (−%9,6)
    return np.r_[up, down, down[-1] * 1.04]                              # dönüş günü


def _dip_closes(n=300):
    up = 40 * 1.003 ** np.arange(n - 3)
    return np.r_[up, up[-1] * np.cumprod([0.988, 0.988, 0.988])]         # üç gün sert satış, eğilim hâlâ yukarı


def test_synthetic_series_trigger_the_real_rule_functions():
    pb = rules.pullback_facts(_bars(ASOF, _pullback_closes(), last_vol=2e6))
    assert pb["ok"] and pb["uptrend"] and pb["near_high"] and pb["pulled_back"] and pb["reversal"]
    assert not rules.check_pullback(_bars(ASOF, _pullback_closes()[:-1]))            # dönüş günü gelmeden sinyal yok
    assert not rules.check_pullback(_bars(ASOF, _pullback_closes(), last_vol=5e5))  # hacimsiz dönüş sayılmaz
    d = rules.dip_facts(_bars(ASOF, _dip_closes()))
    assert d["ok"] and d["rsi2"] < 5 and d["close"] > d["sma200"]
    assert not rules.check_dip(_bars(ASOF, _dip_closes()[:-2]))                      # tek düşüş günü yetmez


def _finviz(monkeypatch, caps, seen=None):
    from swing_trader.small_cap import universe

    def query(self, filters, name, split=False):
        if seen is not None:
            seen.append(dict(filters, _split=split) if split else dict(filters))
        return pd.DataFrame({"Ticker": list(caps), "Market Cap": list(caps.values())})
    monkeypatch.setattr(universe.SmallCapUniverse, "_run_finviz_query", query)


def test_pullback_scan_finds_reversals_in_big_and_small_companies_only(monkeypatch):
    asof = date(2026, 12, 3)
    pull = _bars(asof, _pullback_closes(), last_vol=2e6)
    data = dict(PULL=pull, SMAL=pull.copy(), JUMP=pull.copy(), TINY=pull.copy(),
                FLAT=_bars(asof, np.full(300, 50.0)), OLD=_bars(date(2026, 12, 2), _pullback_closes(), last_vol=2e6))
    caps = dict(PULL="5.0B", SMAL="600.0M", JUMP="3.0B", TINY="250.0M", FLAT="9.0B", OLD="2.0B", GONE="4.0B")
    seen, asked = [], []
    _finviz(monkeypatch, caps, seen)

    def fetch(tickers, a, b):
        asked.append(sorted(tickers))
        return {t: data[t] for t in tickers if t in data}
    monkeypatch.setattr(s, "fetch_bars", fetch)
    monkeypatch.setattr(s, "finviz_is_late", lambda asof, now=None: False)
    res = s.pbk_hits(asof, have=dict(PULL=pull))
    assert [h["ticker"] for h in res["hits"]] == ["JUMP", "PULL", "SMAL"]   # TINY < 300 mln: aday bile değil
    st = res["stats"]                                                    # GONE: veri yok · OLD: bayat bar · FLAT: sinyal yok
    assert (st["candidates"], st["fetched"], st["current_bar"], st["signals"], st["in_pool"]) == (6, 5, 4, 3, 3)
    assert "PULL" not in asked[0] and "TINY" not in asked[0]             # eldeki bar yeniden indirilmez
    hit = res["hits"][1]
    assert hit["cap"] == 5e9 and hit["low"] == float(pull["Low"].iloc[-1]) and hit["key"] > 1.0
    assert seen[0] == s.PBK_FINVIZ_FILTERS and "late_universe" not in st
    # aynı gün sıçrama (ya da kırılım) veren hisse geri çekilme sayılmaz
    monkeypatch.setattr(rules, "check_thrust", lambda df: True)
    res = s.pbk_hits(asof)
    assert res["hits"] == [] and res["stats"]["other_signal"] == 4
    # geç koşu: Finviz'in o güne kayan iki süzgeci atılır
    monkeypatch.setattr(s, "finviz_is_late", lambda asof, now=None: True)
    s.pbk_hits(asof)
    assert set(s.PBK_FINVIZ_FILTERS) - set(seen[-1]) == set(s.PBK_FINVIZ_SAME_DAY_ONLY)


def test_pullback_scan_reports_a_failed_query_instead_of_an_empty_day(monkeypatch):
    from swing_trader.small_cap import universe

    def boom(self, filters, name, split=False):
        self._last_query_errors.append("PBK: timeout")
        return pd.DataFrame()
    monkeypatch.setattr(universe.SmallCapUniverse, "_run_finviz_query", boom)
    monkeypatch.setattr(s, "finviz_is_late", lambda asof, now=None: False)
    assert s.pbk_hits(date(2026, 12, 3))["stats"]["error"] == "UNIVERSE_UNAVAILABLE"


def test_dip_scan_uses_todays_company_value_and_waits_for_missing_prices(monkeypatch):
    asof, listed = date(2026, 12, 3), date(2026, 11, 27)
    dip = _bars(asof, _dip_closes())
    calm = _bars(asof, 40 * 1.003 ** np.arange(300))
    data = dict(BIG=dip, EDGE=dip.copy(), CALM=calm, CALM2=calm.copy(), LATE=_bars(date(2026, 12, 2), _dip_closes()))
    monkeypatch.setattr(s, "fetch_bars", lambda tickers, a, b: {t: data[t] for t in tickers if t in data})
    caps = dict(BIG=2e10, EDGE=1.02e10, CALM=5e10, CALM2=5e10, LATE=3e10)
    res = s.dip_hits(asof, caps, listed)
    (hit,) = res["hits"]                                                  # EDGE: liste gününden beri düştü → 10 mlr altı
    assert hit["ticker"] == "BIG" and hit["key"] == -hit["rsi2"] and hit["rsi2"] < 5
    c = dip["Close"].to_numpy()
    at = int(np.nonzero(pd.to_datetime(dip["Date"]).dt.date.to_numpy() == listed)[0][0])
    assert hit["cap"] == 2e10 * c[-1] / c[at] and 1.02e10 * c[-1] / c[at] < 1e10
    st = res["stats"]
    assert (st["universe"], st["fetched"], st["current_bar"], st["in_pool"], st["signals"]) == (5, 5, 4, 3, 1)
    assert set(res["bars"]) == set(caps)                                  # PBK aynı koşuda yeniden indirmesin
    # listenin çoğunda seans barı yok → veri gelmemiş, karar verilmez
    res = s.dip_hits(asof, dict(BIG=2e10, LATE=3e10, GONE=4e10), listed)
    assert res["hits"] == [] and res["stats"]["error"] == "NO_CURRENT_BARS"


# ── Gece koşusu ─────────────────────────────────────────────────────────────

def _dip(t, rsi2):
    return dict(ticker=t, cap=2e10, close=22.0, rsi2=rsi2, sma200=20.0, sma50=22.5, dv20=5e7, key=-rsi2)


def _pbk(t, key=0.5):
    return dict(ticker=t, cap=5e9, close=22.0, low=21.8, dv20=2e7, key=key)


def test_dip_signals_are_recorded_bought_at_the_next_open_and_sold_by_the_rule(tmp_path):
    L, src = _ledger(tmp_path), FakeSrc()
    src.dip = {ASOF: [_dip("ABC", 3.2), _dip("XYZ", 1.1)]}
    out = _run(L, src, 2025, 6, 16)
    d = out["DIP"]
    assert (d["hits"], d["added"], d["signals"], d["regime"]) == (2, 2, 2, "BULL") and "_bars" not in d
    assert d["elapsed_s"] >= 0 and out["elapsed_s"] >= 0 and "deferred" not in d
    rows = L.trades("DIP")
    assert [(r["ticker"], r["status"], r["key"]) for r in rows] == [("XYZ", "PENDING", -1.1), ("ABC", "PENDING", -3.2)]
    assert rows[0]["details"]["rsi2"] == 1.1 and rows[0]["late_decision"] == 0
    assert L.get_meta("params_dip_sha256") == rules.PARAMS_DIP_SHA256 and L.get_meta("dip_live_start") == "2025-06-13"
    # ertesi koşu: 16 Haziran açılışında alındı; seri yükseliyor → kapanış 5 günlük ortalamanın üstünde → aynı gün satıldı
    src.dip[date(2025, 6, 16)] = [_dip("ABC", 2.0)]                       # hisse giriş günü yeniden sinyal verdi
    _run(L, src, 2025, 6, 17)
    abc = [r for r in L.trades("DIP") if r["ticker"] == "ABC"]
    first, again = abc
    assert (first["status"], first["exit_reason"], first["entry_date"], first["exit_date"], first["bars"]) == (
        "CLOSED", "RULE", "2025-06-16", "2025-06-16", 1)
    assert first["net_pct"] == round(first["ret_pct"] - 0.10, 4) and first["stop"] == round(0.85 * first["entry_price"], 4)
    assert first["iwm_ret"] is not None                                   # kıyas: SPY, aynı açılış → kapanış
    assert again["status"] == "PENDING"                                   # önceki işlem kapandı → yenisi engellenmez
    _run(L, src, 2025, 6, 18)
    assert [r["status"] for r in L.trades("DIP") if r["ticker"] == "ABC"] == ["CLOSED", "CLOSED"]
    rep = L.get_meta("report")["strategies"]["DIP"]
    assert (rep["benchmark"], rep["cost_pct"], rep["fee_per_order"], rep["closed"]) == ("SPY", 0.10, 1.5, 3)
    assert rep["gate"]["status"] == "TOPLANIYOR" and rep["gate"]["need_closed"] == 150 and "sizing" not in rep
    assert runner.run_health(L, now=datetime(2025, 6, 18, 7, 5, tzinfo=NY))["complete"]


def test_dip_does_not_open_a_second_position_while_the_first_is_still_held(tmp_path):
    """Lab: hissede açık işlem varken (önceki çıkış ≥ yeni giriş) yeni giriş yok. Karar giriş günü verilir."""
    L, src = _ledger(tmp_path), FakeSrc()
    b = src.bars["ABC"]
    i = int(np.where(b.Date == pd.Timestamp("2025-06-16"))[0][0])
    b.loc[i:, ["Open", "High", "Low", "Close"]] = b.loc[i:, ["Open", "High", "Low", "Close"]].to_numpy() * 0.97   # düşük kalır
    for k in range(i, i + 4):                                             # dört gün art arda biraz daha düşer
        b.loc[k:, ["Open", "High", "Low", "Close"]] = b.loc[k:, ["Open", "High", "Low", "Close"]].to_numpy() * 0.995
    src.dip = {ASOF: [_dip("ABC", 3.0)], date(2025, 6, 16): [_dip("ABC", 2.0)]}
    _run(L, src, 2025, 6, 16)
    _run(L, src, 2025, 6, 17)
    _run(L, src, 2025, 6, 18)
    first, again = [r for r in L.trades("DIP") if r["ticker"] == "ABC"]
    assert first["status"] == "OPEN" and (again["status"], again["reason"]) == ("SKIPPED", "TICKER_BUSY")


def test_dip_company_list_is_kept_for_a_week_and_a_failed_refresh_falls_back_to_the_old_list(tmp_path):
    L, src = _ledger(tmp_path), FakeSrc()
    _run(L, src, 2025, 6, 16)
    _run(L, src, 2025, 6, 17)
    assert src.universe_calls == 1 and L.get_meta("dip_universe")["asof"] == "2025-06-13"
    _run(L, src, 2025, 6, 23)                                             # 7 gün doldu → yenilenir
    assert src.universe_calls == 2 and L.get_meta("dip_universe")["asof"] == "2025-06-20"
    src.mom_universe = lambda: {}                                         # Finviz çöktü
    out = _run(L, src, 2025, 6, 30)
    assert out["DIP"]["universe_stale"] and out["DIP"]["universe_asof"] == "2025-06-20" and "deferred" not in out["DIP"]
    out = _run(L, src, 2025, 7, 21)                                       # 21 günden eski liste kullanılmaz
    assert out["DIP"]["deferred"] == "UNIVERSE_UNAVAILABLE" and "hits" not in out["DIP"]
    assert "DIP: UNIVERSE_UNAVAILABLE" in runner.run_health(L, now=datetime(2025, 7, 21, 7, 5, tzinfo=NY))["issues"]


def test_pullbacks_follow_the_main_rules_conditions_in_their_own_ledger(tmp_path, monkeypatch):
    L, src = _ledger(tmp_path), FakeSrc()
    src.pbk = {ASOF: [_pbk("ABC", 0.9), _pbk("XYZ", 0.4), _pbk("NOD", 0.2)]}
    src.growth = {"ABC": OK, "XYZ": dict(known=True, ok=False, sales_growth_pct=3.0)}        # NOD: veri yok
    out = _run(L, src, 2025, 6, 16)
    p = out["PBK"]
    assert (p["hits"], p["added"], p["regime"], p["PENDING"], p["GROWTH_FAIL"], p["NO_GROWTH_DATA"]) == (3, 3, "BULL", 1, 1, 1)
    rows = {r["ticker"]: r for r in L.trades("PBK")}
    assert (rows["ABC"]["status"], rows["XYZ"]["reason"], rows["NOD"]["reason"]) == ("PENDING", "GROWTH_FAIL", "NO_GROWTH_DATA")
    assert rows["ABC"]["details"]["signal_low"] == 21.8 and rows["ABC"]["details"]["growth"] == OK
    assert not L.trades("GRW") and not L.trades("DIP")                    # kendi defteri
    assert L.get_meta("params_pbk_sha256") == rules.PARAMS_PBK_SHA256
    _run(L, src, 2025, 6, 17)                                             # çıkış ana kuralla aynı plan (grw_plan)
    abc = L.trades("PBK", statuses=("OPEN",))[0]
    assert abc["entry_date"] == "2025-06-16"
    low = float(src.bars["ABC"].set_index("Date").loc[pd.Timestamp("2025-06-13"), "Low"])
    assert abc["stop"] == round(max(low, 0.92 * abc["entry_price"]), 4) == round(low, 4)   # sinyal gününün dibi
    rep = L.get_meta("report")["strategies"]["PBK"]
    assert (rep["benchmark"], rep["cost_pct"], rep["gate"]["need_closed"]) == ("SPY", 0.50, 60)
    assert rep["sizing"] == report.SIZING_BY["GRW"]
    # piyasa yükselişte değilse SEC'e gidilmez, kayıt "piyasa şartı yok" olur
    src.pbk[date(2025, 6, 17)] = [_pbk("XYZ", 0.4)]
    src.growth_calls.clear()
    monkeypatch.setattr(runner, "_regime_on", lambda bars, index, day: dict(regime="CAUTION"))
    out = _run(L, src, 2025, 6, 18)
    assert out["PBK"]["NOT_BULL"] == 1 and not any(t == "XYZ" for t, _ in src.growth_calls)


def test_pullbacks_defer_when_sec_is_unreachable_and_both_rules_wait_when_time_is_short(tmp_path, monkeypatch):
    L, src = _ledger(tmp_path), FakeSrc()
    src.pbk = {ASOF: [_pbk("ABC", 0.9), _pbk("XYZ", 0.4)]}
    src.growth = {"ABC": OK}

    def boom(ticker, day):
        if ticker == "XYZ":
            raise ConnectionError("sec down")
        return dict(OK)
    monkeypatch.setattr(src, "growth_check", boom)
    out = _run(L, src, 2025, 6, 16)
    assert out["PBK"]["deferred"] == "SEC_UNAVAILABLE" and [r["ticker"] for r in L.trades("PBK")] == ["ABC"]
    h = runner.run_health(L, now=datetime(2025, 6, 16, 7, 5, tzinfo=NY))
    assert "PBK: SEC_UNAVAILABLE" in h["issues"] and not h["complete"]
    # süre bütçesi yetmiyorsa iki adım da ertelenir; yedek tetikleyici sonradan tamamlar
    L2, src2 = ShadowLedger(str(tmp_path / "t.db")), FakeSrc()
    src2.dip = {ASOF: [_dip("ABC", 3.0)]}
    out = _run(L2, src2, 2025, 6, 16, time_budget_s=0)
    assert out["DIP"] == out["PBK"] == dict(deferred="TIME_BUDGET") and not L2.trades("DIP")
    assert {"DIP: TIME_BUDGET", "PBK: TIME_BUDGET"} <= set(runner.run_health(L2, now=datetime(2025, 6, 16, 7, 5, tzinfo=NY))["issues"])
    out = _run(L2, src2, 2025, 6, 16, hour=8, if_needed=True)             # yedek koşu: eksik adımı tamamlar
    assert out["DIP"]["added"] == 1 and L2.trades("DIP")[0]["late_decision"] == 0
    L2.set_meta("params_dip_sha256", "x")
    assert _run(L2, src2, 2025, 6, 17)["DIP"]["error"] == "DIP_PARAMS_CHANGED_WITHOUT_PREREGISTRATION"


# ── Yedek koşu: temiz adımı yeniden koşma ───────────────────────────────────

class _Counting(FakeSrc):
    """Hangi adımın sorgusu kaç kez atıldı?"""
    def __init__(self):
        super().__init__()
        self.n = dict(vce=0, grw=0, dip=0, pbk=0)
        self.pbk_down = False

    def live_vce_hits(self, asof):
        self.n["vce"] += 1
        return super().live_vce_hits(asof)

    def grw_hits(self, asof):
        self.n["grw"] += 1
        return super().grw_hits(asof)

    def dip_hits(self, asof, caps, caps_day):
        self.n["dip"] += 1
        return super().dip_hits(asof, caps, caps_day)

    def pbk_hits(self, asof, have=None):
        self.n["pbk"] += 1
        if self.pbk_down:
            return dict(hits=[], stats=dict(candidates=0, error="UNIVERSE_UNAVAILABLE"))
        return super().pbk_hits(asof, have)


def test_backup_run_redoes_only_the_steps_that_did_not_finish_cleanly(tmp_path):
    """2026-12-07: iki yeni kural eksik diye yeniden koşan yedek, temiz bitmiş GRW ailesini de yeniden sorguladı;
    geç sorgu düştü ve temiz kaydın yerine "evren alınamadı" yazıldı. Yedek koşu yalnız eksiği tamamlamalı."""
    L, src = _ledger(tmp_path), _Counting()
    src.grw = {ASOF: [dict(ticker="ABC", cap=5e9, close=21.0, low=20.5, dv20=3e7, key=0.5)]}
    src.growth = {"ABC": OK}
    src.dip = {ASOF: [_dip("XYZ", 3.0)]}
    src.pbk_down = True
    out = _run(L, src, 2025, 6, 16)                                         # ilk koşu: PBK'nın sorgusu düştü
    assert out["PBK"]["deferred"] == "UNIVERSE_UNAVAILABLE" and src.n == dict(vce=1, grw=1, dip=1, pbk=1)
    first = {k: dict(out[k]) for k in ("H6", "GRW", "GRWA", "SML", "THR", "DIP", "MOM")}
    src.pbk_down = False
    src.pbk = {ASOF: [_pbk("ABC", 0.9)]}
    out = _run(L, src, 2025, 6, 16, hour=8, if_needed=True)                 # yedek: yalnız PBK koşar
    assert src.n == dict(vce=1, grw=1, dip=1, pbk=2)
    for k, v in first.items():
        assert out[k] == dict(v, kept=True), k
    assert "kept" not in out["PBK"] and not out["PBK"].get("deferred") and len(L.trades("PBK")) == 1
    assert not [i for i in runner.run_health(L, now=datetime(2025, 6, 16, 8, 5, tzinfo=NY))["issues"]
                if i.split(":")[0] in runner.KEEP_STEPS]
    out = _run(L, src, 2025, 6, 16, hour=8, if_needed=True)                 # artık tam: sonraki yedek hiçbir şey yapmaz
    assert out["skipped"] == "ALREADY_COMPLETE" and src.n == dict(vce=1, grw=1, dip=1, pbk=2)
    assert L.get_meta("last_run")["GRW"]["kept"]                            # taşınan sonuç temiz kayıt olarak kaldı
    out = _run(L, src, 2025, 6, 16, hour=9)                                 # elle tetikleme: her adım baştan
    assert "kept" not in out["GRW"] and src.n == dict(vce=2, grw=2, dip=2, pbk=3)
    out = _run(L, src, 2025, 6, 17, if_needed=True)                         # yeni seans: hiçbir şey taşınmaz
    assert "kept" not in out["GRW"] and "kept" not in out["DIP"] and src.n == dict(vce=3, grw=3, dip=3, pbk=4)


def test_backup_run_redoes_the_whole_group_that_shares_one_query(tmp_path):
    """GRW, GRWA, SML ve THR tek sorguyu paylaşır: biri temiz değilse dördü de yeniden koşar (kayıtlar idempotent)."""
    L, src = _ledger(tmp_path), _Counting()
    _run(L, src, 2025, 6, 16)
    lr = L.get_meta("last_run")
    lr["THR"] = dict(deferred="SEC_UNAVAILABLE")
    L.set_meta("last_run", lr)
    out = _run(L, src, 2025, 6, 16, hour=8, if_needed=True)
    assert src.n["grw"] == 2 and "kept" not in out["GRW"] and "kept" not in out["THR"] and out["DIP"]["kept"]
    assert runner._clean_steps(dict(lr, error="PARAMS_CHANGED_WITHOUT_PREREGISTRATION")) == {}


def test_late_queries_are_split_up_front(monkeypatch):
    """Geç sorgular 1000 satırı aşar (2026-12-07: 1.120 ve 1.040) → Finviz'in satır sınırına takılmasın diye bölünür."""
    seen = []
    _finviz(monkeypatch, {}, seen)
    monkeypatch.setattr(s, "finviz_is_late", lambda asof, now=None: True)
    s.pbk_hits(date(2026, 12, 4))
    s.grw_hits(date(2026, 12, 4))
    assert [f.get("_split") for f in seen] == [True, True] and "Change" not in seen[0] and "Change" not in seen[1]
    seen.clear()
    monkeypatch.setattr(s, "finviz_is_late", lambda asof, now=None: False)
    s.pbk_hits(date(2026, 12, 4))
    s.grw_hits(date(2026, 12, 4))
    assert ["_split" in f for f in seen] == [False, False] and seen[0] == s.PBK_FINVIZ_FILTERS


# ── Ekran için API yardımcıları ─────────────────────────────────────────────

def test_shadow_api_keeps_every_rule_visible_when_one_rule_trades_daily():
    from api.routers.shadow import recent_per_rule, rule_totals
    rows = [dict(id=i, strategy="DIP", status="CLOSED", signal_date=f"2026-11-{1 + i % 28:02d}") for i in range(400)]
    rows += [dict(id=900, strategy="H4", status="OPEN", signal_date="2026-09-01"),
             dict(id=901, strategy="MOM", status="PENDING", signal_date="2026-08-31")]
    out = recent_per_rule(rows, per_rule=150, limit=3000)
    assert sum(r["strategy"] == "DIP" for r in out) == 150 and {r["strategy"] for r in out} == {"DIP", "H4", "MOM"}
    assert out[0]["signal_date"] == "2026-11-28" and len(recent_per_rule(rows, 150, 10)) == 10
    assert rule_totals(rows) == dict(DIP=dict(CLOSED=400), H4=dict(OPEN=1), MOM=dict(PENDING=1))
