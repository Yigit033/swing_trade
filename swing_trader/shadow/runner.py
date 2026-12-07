"""Gölge sinyallerin günlük koşusu (H4, H5, H6/H6S/H6SR, MOM, GRW ailesi, DIP, PBK). Ana ürünün işlemlerine DOKUNMAZ.

Sıra: yeni H6 sinyalleri → yeni H5 olayları → yeni H4 olayları → MOM ay sonu kararı (yalnız ay sonu
seansı için) → GRW büyüme + kırılım (+ GRWA, SML, THR) → DIP panik dibi → PBK geri çekilme dönüşü →
bekleyen/açık gölge işlemlerin güncellenmesi → rapor + terfi kapısı.
Her adım ayrı try/except: biri düşerse diğerleri çalışır.

Karar zamanı: sinyal ``decided_at`` ile yazılır. Bu zaman girişin açılışından (09:30 ET)
sonraysa ``late_decision=1`` — bu işlemler terfi değerlendirmesine girmez (Ek C).
Bu yüzden asıl tetik, NY gece yarısından sonra ve açılıştan ÖNCE koşan cron'dur
(.github/workflows/shadow-run.yml, 05:15/06:15/07:15 UTC — GitHub'ın saatlerce gecikmesine pay bırakır).
"""
from __future__ import annotations

import logging
import time as _time
from datetime import date, datetime, timedelta, timezone
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ..utils.market_calendar import (
    is_trading_day,
    last_completed_session,
    next_trading_day,
    prev_trading_day,
)
from . import rules
from .ledger import ShadowLedger
from .reading import reading_report
from .report import champion_report, strategy_report

logger = logging.getLogger(__name__)
NY = ZoneInfo("America/New_York")
H5_LOOKBACK_SESSIONS = 3          # Yahoo EPS'i geç doldurursa son 3 tepki seansı yeniden taranır
H4_MAX_DAYS_PER_RUN = 1           # yoğun günde ~2.400 Form 4 → ~5 dk (SEC hız sınırı); sabah 2 cron
WARMUP_SESSIONS = 40              # ATR14 + seans hizalaması için sinyal öncesi pay


def _start_before(day: date, n_sessions: int = WARMUP_SESSIONS + 30) -> date:
    """``day``'den ``n_sessions`` seans önceki gün (ATR + hacim ortalamaları için pay)."""
    d, k = day, 0
    while k < n_sessions:
        d = prev_trading_day(d)
        k += 1
    return d


def _utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _entry_open(signal_day: date) -> datetime:
    """``signal_day`` sinyalinin girişi: sonraki seansın 09:30 ET açılışı (karar için son an)."""
    entry = next_trading_day(signal_day)
    return datetime(entry.year, entry.month, entry.day, 9, 30, tzinfo=NY)


def _late(decided_at: datetime, signal_day: date) -> int:
    return int(decided_at > _entry_open(signal_day))


def _sec_closed(day: date) -> bool:
    """EDGAR federal tatillerde (gözlenen gün dahil) dosyalama kabul etmez: o günün Form 4 indeksi
    hiç yayımlanmaz. Bu günü beklemek yalnız sahte "H4: BACKLOG" üretir (2026-11-26 Şükran Günü)."""
    from pandas.tseries.holiday import USFederalHolidayCalendar
    return len(USFederalHolidayCalendar().holidays(day, day)) > 0


def _frame(bars: Dict[str, pd.DataFrame], t: str, start: date, end: date) -> Optional[pd.DataFrame]:
    df = bars.get(t)
    if df is None or len(df) == 0:
        return None
    f = rules.align(df, rules.sessions_between(start, end))
    # Veri gecikmesi: son 1–2 seansın barı henüz yayımlanmamış olabilir. Bunları "eksik seans"
    # (lab: tut) değil "henüz gelmedi" say — giriş kalıcı atlanmasın, zaman çıkışı bir gün
    # önceki kapanışla yapılmasın; karar bir sonraki koşuya kalsın.
    k = 0
    while k < 2 and len(f) and pd.isna(f["Close"].iloc[-1]):
        f = f.iloc[:-1]
        k += 1
    return f


def _qualify_signal(src, t: str, frame: pd.DataFrame, signal_day: date) -> Optional[str]:
    """Havuz kontrolü (Bölüm 0). None = uygun; aksi halde ret nedeni."""
    idx = list(frame.index.date)
    if signal_day not in idx:
        return "NO_SIGNAL_BAR"
    ok, facts = rules.pool_member(frame, idx.index(signal_day), src.shares_outstanding(t))
    return None if ok else "NOT_IN_POOL"


# ── H5 ───────────────────────────────────────────────────────────────────────

def run_h5(ledger: ShadowLedger, src, universe: set, asof: date, now: datetime) -> Dict:
    sessions, d = [], asof
    while len(sessions) < H5_LOOKBACK_SESSIONS:
        sessions.append(d)
        d = prev_trading_day(d)
    sessions = sorted(sessions)
    rep = src.earnings_reporters(prev_trading_day(sessions[0]) - timedelta(days=4), asof)
    if rep is None or rep.empty:
        return dict(reporters=0, candidates=0, events=0)
    cand = [t for t in rep.index if t in universe]
    if "Marketcap" in rep.columns:
        mc = rep["Marketcap"]
        cand = [t for t in cand if pd.isna(mc.get(t)) or 1.5e8 <= float(mc.get(t)) <= 2e10]
    if "Surprise(%)" in rep.columns:
        # Gevşek ön filtre (aynı Yahoo verisi): takvim sürprizi ≥ %5 ya da henüz boş. Kesin
        # kural (≥ %10 vb.) lab'ın kaynağı get_earnings_dates ile aşağıda uygulanır. Yoğun
        # sezonda yüzlerce gereksiz Yahoo isteğini (rate-limit) önler.
        sp = rep["Surprise(%)"]
        cand = [t for t in cand if pd.isna(sp.get(t)) or float(sp.get(t)) >= 5.0]
    events = []
    for t in cand:
        try:
            rows = src.earnings_rows(t)
        except Exception as e:
            logger.debug("earnings_rows %s: %s", t, e)
            continue
        for x in rows:
            if not rules.h5_qualifies(x.get("surprise"), x.get("est"), x.get("rep")):
                continue
            R = rules.h5_reaction_session(x["ts"])
            if R in sessions:
                events.append(dict(ticker=t, R=R, surprise=float(x["surprise"]), ts=x["ts"]))
    added = 0
    if events:
        start = _start_before(sessions[0])
        bars = src.fetch_bars({e["ticker"] for e in events}, start, asof)
        for e in events:
            frame = _frame(bars, e["ticker"], start, asof)
            if frame is None:
                continue
            idx = list(frame.index.date)
            if e["R"] not in idx:
                continue
            i = idx.index(e["R"])
            c = frame["Close"]
            if not (i > 0 and c.iloc[i] > c.iloc[i - 1]):      # NaN karşılaştırması False
                continue                                         # pozitif tepki yok → olay değil
            why = _qualify_signal(src, e["ticker"], frame, e["R"])
            added += ledger.add_trade(dict(
                strategy="H5", ticker=e["ticker"], event_date=e["R"].isoformat(),
                signal_date=e["R"].isoformat(), decided_at=_utc_iso(now), key=e["surprise"],
                status="SKIPPED" if why else "PENDING", reason=why,
                late_decision=_late(now, e["R"]), warmup=0,
                details=dict(report_ts=e["ts"], surprise=e["surprise"]),
            ))
    return dict(reporters=int(len(rep)), candidates=len(cand), events=len(events), added=added)


# ── H4 ───────────────────────────────────────────────────────────────────────

def run_h4(ledger: ShadowLedger, src, universe: set, today_et: date, now: datetime,
           max_days: int = H4_MAX_DAYS_PER_RUN, deadline: float = None) -> Dict:
    obs = ledger.get_meta("h4_observation_start")
    if not obs:
        obs = today_et.isoformat()
        ledger.set_meta("h4_observation_start", obs)
    obs_d = date.fromisoformat(obs)
    done = set(ledger.get_meta("h4_processed", []) or [])
    todo, d = [], max(obs_d, today_et - timedelta(days=10))
    while d < today_et:                              # bugünün dosyalaması 22:00 ET'ye kadar sürer
        if d.weekday() < 5 and d.isoformat() not in done and not _sec_closed(d):
            todo.append(d)
        d += timedelta(days=1)
    out = dict(observation_start=obs, pending_days=[x.isoformat() for x in todo], processed=[])
    for F in todo[:max_days]:
        if deadline and _time.monotonic() > deadline:
            break
        try:
            filings = src.fetch_form4_filings(F)
        except src.SecIndexMissing:
            if (today_et - F).days > 4:              # indeks 4 günde de gelmediyse kalıcı olarak boş gün
                done.add(F.isoformat())
            continue
        errors = sum(1 for f in filings if "error" in f)
        rows = [r for f in filings if "error" not in f for r in rules.h4_purchase_rows(f)]
        ledger.add_purchases(rows)
        tickers = {r["ticker"] for r in rows if r["ticker"]}
        prior = {t: date.fromisoformat(v) for t, v in ledger.last_event_dates("H4").items() if v}
        # 61 gün: pencere içindeki önceki dosyalama günlerinin de tam (30 g) penceresi olsun.
        window = ledger.purchases(tickers, (F - timedelta(days=61)).isoformat(), F.isoformat())
        evs = [e for e in rules.h4_events(pd.DataFrame(window), prior, obs_d) if e["event_date"] == F]
        added = _record_h4(ledger, src, universe, evs, F, today_et, now)
        done.add(F.isoformat())
        ledger.set_meta("h4_processed", sorted(done)[-60:])
        out["processed"].append(dict(day=F.isoformat(), filings=len(filings), fetch_errors=errors,
                                     purchases=len(rows), events=len(evs), added=added))
    return out


def _record_h4(ledger, src, universe, evs, F: date, today_et: date, now: datetime) -> int:
    if not evs:
        return 0
    t_day = rules.last_session_on_or_before(F)
    asof = last_completed_session(now)
    start = _start_before(t_day)
    in_uni = [e for e in evs if e["ticker"] in universe]
    bars = src.fetch_bars({e["ticker"] for e in in_uni}, start, asof) if in_uni else {}
    added = 0
    for e in evs:
        why = None
        if e["ticker"] not in universe:
            why = "NOT_IN_UNIVERSE"
        else:
            frame = _frame(bars, e["ticker"], start, asof)
            why = "NO_PRICE_DATA" if frame is None else _qualify_signal(src, e["ticker"], frame, t_day)
        # Olay pool dışı olsa da kaydedilir: lab'daki 60 gün kuralı TÜM olayları sayar.
        added += ledger.add_trade(dict(
            strategy="H4", ticker=e["ticker"], event_date=F.isoformat(), signal_date=t_day.isoformat(),
            decided_at=_utc_iso(now), key=e["value"], status="SKIPPED" if why else "PENDING",
            reason=why, late_decision=_late(now, t_day), warmup=int(e["warmup"]),
            details=dict(insiders=e["insiders"], value=e["value"]),
        ))
    return added


# ── H6 "Sade VCE" (Ek F) ─────────────────────────────────────────────────────

def run_h6(ledger: ShadowLedger, src, asof: date, now: datetime, res: Optional[Dict] = None) -> Dict:
    """Canlı evren + canlı parçalarla VCE (tetikten sonraki katmanlar yok). Ayrı kural kilidi."""
    if ledger.get_meta("params_h6_sha256") is None:
        ledger.set_meta("params_h6_sha256", rules.PARAMS_H6_SHA256)
        ledger.set_meta("h6_live_start", asof.isoformat())
    if ledger.get_meta("params_h6_sha256") != rules.PARAMS_H6_SHA256:
        return dict(error="H6_PARAMS_CHANGED_WITHOUT_PREREGISTRATION")
    res = res if res is not None else src.live_vce_hits(asof)
    added = 0
    for h in res["hits"]:
        added += ledger.add_trade(dict(
            strategy="H6", ticker=h["ticker"], event_date=asof.isoformat(), signal_date=asof.isoformat(),
            decided_at=_utc_iso(now), key=float(h["dv20"]), status="PENDING",
            late_decision=_late(now, asof), warmup=0,
            details=dict(dv20=float(h["dv20"]), close=float(h["close"])),
        ))
    return dict(hits=len(res["hits"]), added=added, **res.get("stats", {}))


def _small_cap_regime(src, asof: date) -> Optional[Dict]:
    """Canlı ``regime_from_spy_close`` kuralları, IWM 1 yıllık kapanış + VIX ile. Son bar asof değilse None."""
    from ..small_cap.regime_logic import regime_from_spy_close
    bars = src.fetch_bars({"IWM", "^VIX"}, asof - timedelta(days=400), asof)
    iwm = bars.get("IWM")
    if iwm is None or len(iwm) == 0:
        return None
    iwm = iwm.dropna(subset=["Close"]).sort_values("Date")
    if pd.Timestamp(iwm["Date"].iloc[-1]).date() != asof:
        return None                                    # veri gecikmesi → karar sonraki koşuya
    vix = bars.get("^VIX")
    v = float(vix.dropna(subset=["Close"])["Close"].iloc[-1]) if vix is not None and len(vix) else None
    return regime_from_spy_close(iwm["Close"].tail(252).reset_index(drop=True), v)


def run_h6s(ledger: ShadowLedger, src, asof: date, now: datetime, res: Dict, name: str = "H6S") -> Dict:
    """Ek J2: H6 isabetleri + küçük hisse piyasa freni (BEAR giriş yok, CAUTION en çok 1 açık).

    ``name="H6SR"`` (Ek Q): aynı giriş ve fren, kendi defteri/kilidi; çıkış ``rules.RUNNERS``.
    """
    p = rules.PARAMS_H6S                                  # giriş + fren iki varyantta da aynı
    sha = {"H6S": rules.PARAMS_H6S_SHA256, "H6SR": rules.PARAMS_H6SR_SHA256}[name]
    key = name.lower()
    if ledger.get_meta(f"params_{key}_sha256") is None:
        ledger.set_meta(f"params_{key}_sha256", sha)
        ledger.set_meta(f"{key}_live_start", asof.isoformat())
    if ledger.get_meta(f"params_{key}_sha256") != sha:
        return dict(error=f"{name}_PARAMS_CHANGED_WITHOUT_PREREGISTRATION")
    hits = sorted(res.get("hits") or [], key=lambda h: -float(h["dv20"]))
    if not hits:
        return dict(hits=0, added=0)
    reg = _small_cap_regime(src, asof)
    if reg is None:
        return dict(hits=len(hits), deferred="IWM_BAR_MISSING")
    regime = str(reg.get("regime", "UNKNOWN")).upper()
    active = ledger.trades(name, statuses=("PENDING", "OPEN"))
    busy = {t["ticker"] for t in active}
    n_active, added, counts = len(active), 0, {}
    for h in hits:
        why = None
        if regime == "BEAR" and p["bear_block"]:
            why = "BEAR_REGIME"
        elif regime == "CAUTION" and n_active >= p["caution_max_concurrent"]:
            why = "CAUTION_CAPACITY"
        elif h["ticker"] in busy:
            why = "TICKER_BUSY"
        n = ledger.add_trade(dict(
            strategy=name, ticker=h["ticker"], event_date=asof.isoformat(), signal_date=asof.isoformat(),
            decided_at=_utc_iso(now), key=float(h["dv20"]), status="SKIPPED" if why else "PENDING",
            reason=why, late_decision=_late(now, asof), warmup=0,
            details=dict(dv20=float(h["dv20"]), regime=regime, regime_index="IWM"),
        ))
        added += n
        if n and not why:
            n_active += 1
            busy.add(h["ticker"])
        counts[why or "PENDING"] = counts.get(why or "PENDING", 0) + 1
    return dict(hits=len(hits), regime=regime, added=added, **counts)


# ── MOM "Lider rotasyonu" (Ek U; kural lab/rotation.py ile birebir) ──────────

MOM_HISTORY_DAYS = 430            # 252 seans (12-1 skoru) + SMA200 için takvim günü payı
MOM_MIN_CURRENT = 0.8             # evrenin en az bu oranında karar günü barı yoksa veri gelmemiştir → ertele


def _regime_on(bars: Dict[str, pd.DataFrame], index: str, day: date) -> Optional[Dict]:
    """Canlı ``regime_from_spy_close`` kuralları, ``index`` kapanışlarıyla, ``day`` itibarıyla
    (lab/h0_signals.regime_series: son 252 kapanış + o günün VIX'i). ``day`` barı yoksa None."""
    from ..small_cap.regime_logic import regime_from_spy_close

    def upto(sym):
        df = bars.get(sym)
        if df is None or len(df) == 0:
            return None
        df = df.dropna(subset=["Close"]).sort_values("Date")
        df = df[pd.to_datetime(df["Date"]).dt.date.to_numpy() <= day]
        return df if len(df) else None

    px = upto(index)
    if px is None or pd.Timestamp(px["Date"].iloc[-1]).date() != day:
        return None
    vix = upto("^VIX")
    v = float(vix["Close"].iloc[-1]) if vix is not None else None
    return regime_from_spy_close(px["Close"].tail(252).reset_index(drop=True), v)


def run_mom(ledger: ShadowLedger, src, asof: date, now: datetime) -> Dict:
    """Ay sonu seansında rotasyon kararı: satılacaklar işaretlenir, alınacaklar PENDING yazılır.

    Karar günü t = ``asof``'a kadar olan son ay sonu seansı. Daha önce işlenmediyse şimdi işlenir; koşu o
    sabah kaçtıysa sonraki koşu aynı günü geç işler ve kararlar "geç" işaretlenir (değerlendirme dışı).
    Evren ya da t barları yoksa ``deferred`` döner → sağlık "eksik", yedek tetikleyiciler yeniden dener.
    """
    sha = rules.PARAMS_MOM_SHA256
    if ledger.get_meta("params_mom_sha256") is None:
        ledger.set_meta("params_mom_sha256", sha)
        ledger.set_meta("mom_live_start", asof.isoformat())
    if ledger.get_meta("params_mom_sha256") != sha:
        return dict(error="MOM_PARAMS_CHANGED_WITHOUT_PREREGISTRATION")
    live_start = date.fromisoformat(ledger.get_meta("mom_live_start"))
    t = rules.last_month_end_session(asof)
    done = ledger.get_meta("mom_last_rebalance")
    if t < live_start or (done and str(done) >= t.isoformat()):
        return dict(rebalance=None, last_rebalance=done)       # bu koşuda karar günü yok
    uni = src.mom_universe()
    if not uni:
        return dict(rebalance=t.isoformat(), deferred="UNIVERSE_UNAVAILABLE")
    rows = [r for r in ledger.trades("MOM", statuses=("PENDING", "OPEN"))
            if not (r.get("details") or {}).get("sell_signal_date")]
    held = [r["ticker"] for r in rows]
    tickers = set(uni) | set(held)
    h0 = t - timedelta(days=MOM_HISTORY_DAYS)
    bars = src.fetch_bars(tickers | {"SPY", "^VIX"}, h0, asof)
    reg = _regime_on(bars, "SPY", t)
    if reg is None:
        return dict(rebalance=t.isoformat(), deferred="SPY_BAR_MISSING", universe=len(uni))
    regime = str(reg.get("regime", "UNKNOWN")).upper()
    sessions = rules.sessions_between(h0, t)
    facts: Dict[str, Dict] = {}
    current = 0
    for tk in sorted(tickers):
        df = bars.get(tk)
        if df is None or len(df) == 0:
            continue
        f = rules.align(df, sessions)
        facts[tk] = rules.mom_facts(f, len(f) - 1, uni.get(tk))
        current += int(tk in uni and np.isfinite(facts[tk]["close"]))
    if current < MOM_MIN_CURRENT * len(uni):
        return dict(rebalance=t.isoformat(), deferred="NO_CURRENT_BARS", universe=len(uni), current_bar=current)
    d = rules.mom_decide(facts, held, regime)
    by_ticker = {r["ticker"]: r for r in rows}
    for tk, why in d["sells"]:
        r = by_ticker[tk]
        ledger.update_trade(r["id"], dict(details=dict(
            r.get("details") or {}, sell_signal_date=t.isoformat(), sell_reason=why,
            sell_decided_at=_utc_iso(now), sell_late=_late(now, t))))
    added = 0
    for tk in d["buys"]:
        added += ledger.add_trade(dict(
            strategy="MOM", ticker=tk, event_date=t.isoformat(), signal_date=t.isoformat(),
            decided_at=_utc_iso(now), key=float(facts[tk]["score"]), status="PENDING",
            late_decision=_late(now, t), warmup=0,
            details=dict(score=round(float(facts[tk]["score"]), 4), rank=d["rank"][tk], regime=regime,
                         cap=float(uni[tk]) if uni.get(tk) else None)))
    ledger.set_meta("mom_last_rebalance", t.isoformat())
    return dict(rebalance=t.isoformat(), regime=regime, universe=len(uni), current_bar=current,
                eligible=d["eligible"], held=len(held), sells=len(d["sells"]), buys=len(d["buys"]), added=added)


def update_mom(ledger: ShadowLedger, src, asof: date) -> Dict:
    """MOM işlemleri: giriş (sinyalden sonraki ilk açılış), günlük değerleme ve — satış kararı verilmişse —
    karardan sonraki ilk açılıştan çıkış. Çıkış aylık sıraya bağlı olduğundan ``plan_trade`` kullanılmaz."""
    active = ledger.trades("MOM", statuses=("PENDING", "OPEN"))
    if not active:
        return dict(active=0)
    first = min(date.fromisoformat(t["signal_date"]) for t in active)
    bars = src.fetch_bars({t["ticker"] for t in active} | {"SPY"}, first - timedelta(days=7), asof)
    spy = _frame(bars, "SPY", first, asof)
    cost = rules.PARAMS_MOM["cost_pct"]
    counts = dict(active=len(active), opened=0, closed=0, skipped=0, pending=0)
    for t in active:
        frame = _frame(bars, t["ticker"], date.fromisoformat(t["signal_date"]), asof)
        if frame is None or len(frame) < 2:               # giriş günü barı henüz gelmedi
            counts["pending"] += 1
            continue
        idx = list(frame.index.date)                       # idx[0] = karar günü, idx[1] = giriş günü
        O, C = frame["Open"].to_numpy(dtype=float), frame["Close"].to_numpy(dtype=float)
        if not np.isfinite(O[1]) or O[1] <= 0:             # lab: açılış barı yoksa alım yapılmaz
            ledger.update_trade(t["id"], dict(status="SKIPPED", reason="NO_ENTRY_BAR"))
            counts["skipped"] += 1
            continue
        det = dict(t.get("details") or {})
        o, exit_i = float(O[1]), None
        if det.get("sell_signal_date"):                    # karardan sonraki ilk açılış barı
            sell = date.fromisoformat(det["sell_signal_date"])
            exit_i = next((j for j, d in enumerate(idx) if d > sell and np.isfinite(O[j])), None)
        counts["opened"] += int(t["status"] == "PENDING")
        closes = [j for j in range(1, len(idx) if exit_i is None else exit_i) if np.isfinite(C[j])]
        path = [[idx[j].isoformat(), float(C[j])] for j in closes]
        upd = dict(entry_date=idx[1].isoformat(), entry_price=round(o, 4))
        if exit_i is not None:
            xp = float(O[exit_i])
            ret = 100.0 * (xp / o - 1)
            path.append([idx[exit_i].isoformat(), xp])
            upd.update(status="CLOSED", exit_date=idx[exit_i].isoformat(), exit_price=round(xp, 4),
                       exit_reason=det.get("sell_reason"), bars=exit_i - 1, mark_price=round(xp, 4),
                       mark_date=idx[exit_i].isoformat(), ret_pct=round(ret, 4), net_pct=round(ret - cost, 4),
                       iwm_ret=_index_ret(spy, idx[1], idx[exit_i], "Open"))     # SPY, aynı açılış→açılış
            if det.get("sell_late"):                       # geç verilen satış kararı → değerlendirme dışı
                upd["late_decision"] = 1
            counts["closed"] += 1
        elif closes:
            m = closes[-1]
            upd.update(status="OPEN", bars=m - 1, mark_price=round(float(C[m]), 4), mark_date=idx[m].isoformat(),
                       ret_pct=round(100.0 * (float(C[m]) / o - 1), 4))
        else:
            upd.update(status="OPEN")
        upd["details"] = dict(det, path=path)
        ledger.update_trade(t["id"], upd)
    return counts


# ── GRW "Büyüme + kırılım" (Ek W; kural lab/pro_rules.py "lider şartsız" kıyası ile birebir) ──

def run_grw(ledger: ShadowLedger, src, asof: date, now: datetime, res: Optional[Dict] = None) -> Dict:
    """Havuz G'de VCE kırılımı + SEC büyüme şartı + SPY rejimi BULL → PENDING; elenenler nedeniyle SKIPPED.

    Finviz, SPY barı ya da SEC'e ulaşılamazsa ``deferred`` döner (sağlık "eksik" → yedek tetikleyiciler yeniden
    dener; yazılan kayıtlar idempotent). Rejim BULL değilken SEC'e hiç gidilmez (alım zaten yok).
    """
    p = rules.PARAMS_GRW
    sha = rules.PARAMS_GRW_SHA256
    if ledger.get_meta("params_grw_sha256") is None:
        ledger.set_meta("params_grw_sha256", sha)
        ledger.set_meta("grw_live_start", asof.isoformat())
    if ledger.get_meta("params_grw_sha256") != sha:
        return dict(error="GRW_PARAMS_CHANGED_WITHOUT_PREREGISTRATION")
    res = res if res is not None else src.grw_hits(asof)
    stats = dict(res.get("stats") or {})
    if stats.get("error"):
        return dict(deferred=stats.pop("error"), **stats)
    hits = sorted(res.get("hits") or [], key=lambda h: -float(h.get("key") or 0))
    if not hits:
        return dict(hits=0, added=0, **stats)
    reg = _regime_on(src.fetch_bars({"SPY", "^VIX"}, asof - timedelta(days=400), asof), "SPY", asof)
    if reg is None:
        return dict(hits=len(hits), deferred="SPY_BAR_MISSING", **stats)
    regime = str(reg.get("regime", "UNKNOWN")).upper()
    busy = {t["ticker"] for t in ledger.trades("GRW", statuses=("PENDING", "OPEN"))}
    added, counts = 0, {}
    for h in hits:
        why, g = None, {}
        if regime != p["buy_regime"]:
            why = "NOT_BULL"
        elif h["ticker"] in busy:
            why = "TICKER_BUSY"
        else:
            try:
                g = src.growth_check(h["ticker"], asof)
            except Exception as e:                        # SEC'e ulaşılamadı → yanlış "veri yok" yazma, ertele
                logger.warning("GRW growth check failed for %s: %s", h["ticker"], e)
                return dict(hits=len(hits), regime=regime, added=added, deferred="SEC_UNAVAILABLE", **stats, **counts)
            if not g.get("known"):
                why = "NO_GROWTH_DATA"
            elif not g.get("ok"):
                why = "GROWTH_FAIL"
        n = ledger.add_trade(dict(
            strategy="GRW", ticker=h["ticker"], event_date=asof.isoformat(), signal_date=asof.isoformat(),
            decided_at=_utc_iso(now), key=float(h.get("key") or 0), status="SKIPPED" if why else "PENDING",
            reason=why, late_decision=_late(now, asof), warmup=0,
            details=dict(regime=regime, cap=float(h["cap"]), close=float(h["close"]), signal_low=float(h["low"]),
                         ret_12m=float(h.get("key") or 0), growth=g or None)))
        added += n
        if n and not why:
            busy.add(h["ticker"])
        counts[why or "PENDING"] = counts.get(why or "PENDING", 0) + 1
    return dict(hits=len(hits), regime=regime, added=added, **stats, **counts)


def run_grwa(ledger: ShadowLedger, src, asof: date, now: datetime, res: Optional[Dict] = None) -> Dict:
    """Ek AE — GRW'nin piyasa şartsız rakibi: aynı kırılımlar + SEC büyüme şartı, HER rejimde PENDING.

    Rejim yalnız ayrıntıya yazılır (sonradan rejime göre ayırmak için); SPY barı yoksa da kayıt yapılır.
    SEC'e ulaşılamazsa ``deferred`` (kayıtlar idempotent, sonraki koşu tamamlar). GRW kaydına dokunmaz.
    """
    sha = rules.PARAMS_GRWA_SHA256
    if ledger.get_meta("params_grwa_sha256") is None:
        ledger.set_meta("params_grwa_sha256", sha)
        ledger.set_meta("grwa_live_start", asof.isoformat())
    if ledger.get_meta("params_grwa_sha256") != sha:
        return dict(error="GRWA_PARAMS_CHANGED_WITHOUT_PREREGISTRATION")
    res = res if res is not None else src.grw_hits(asof)
    stats = dict(res.get("stats") or {})
    if stats.get("error"):
        return dict(deferred=stats.pop("error"), **stats)
    hits = sorted(res.get("hits") or [], key=lambda h: -float(h.get("key") or 0))
    if not hits:
        return dict(hits=0, added=0, **stats)
    reg = _regime_on(src.fetch_bars({"SPY", "^VIX"}, asof - timedelta(days=400), asof), "SPY", asof)
    regime = None if reg is None else str(reg.get("regime", "UNKNOWN")).upper()
    busy = {t["ticker"] for t in ledger.trades("GRWA", statuses=("PENDING", "OPEN"))}
    added, counts = 0, {}
    for h in hits:
        why, g = None, {}
        if h["ticker"] in busy:
            why = "TICKER_BUSY"
        else:
            try:
                g = src.growth_check(h["ticker"], asof)
            except Exception as e:
                logger.warning("GRWA growth check failed for %s: %s", h["ticker"], e)
                return dict(hits=len(hits), regime=regime, added=added, deferred="SEC_UNAVAILABLE", **stats, **counts)
            if not g.get("known"):
                why = "NO_GROWTH_DATA"
            elif not g.get("ok"):
                why = "GROWTH_FAIL"
        n = ledger.add_trade(dict(
            strategy="GRWA", ticker=h["ticker"], event_date=asof.isoformat(), signal_date=asof.isoformat(),
            decided_at=_utc_iso(now), key=float(h.get("key") or 0), status="SKIPPED" if why else "PENDING",
            reason=why, late_decision=_late(now, asof), warmup=0,
            details=dict(regime=regime, cap=float(h["cap"]), close=float(h["close"]), signal_low=float(h["low"]),
                         ret_12m=float(h.get("key") or 0), growth=g or None)))
        added += n
        if n and not why:
            busy.add(h["ticker"])
        counts[why or "PENDING"] = counts.get(why or "PENDING", 0) + 1
    return dict(hits=len(hits), regime=regime, added=added, **stats, **counts)


WIDE_KINDS = (("SML", rules.PARAMS_SML_SHA256), ("THR", rules.PARAMS_THR_SHA256))


def run_wide(ledger: ShadowLedger, src, asof: date, now: datetime, res: Dict) -> Dict:
    """Ek AF — ana kuralın bulamadığı iki tür, yalnız kayıt: SML (küçük şirkette VCE kırılımı) ve THR (sıkışmasız
    hacimli sıçrama). ``res`` = GRW'nin aynı ``grw_hits`` sonucu (``wide`` listesi; ek sorgu yok).

    Her isabette SEC büyüme şartına HER rejimde bakılır (ekranda "büyüme tutuyor mu" görünsün diye); kayıt yalnız
    büyüme tamam VE SPY rejimi BULL ise PENDING, değilse nedeniyle SKIPPED. SEC ya da SPY barı yoksa ``deferred``.
    Dönüş: {"SML": {...}, "THR": {...}}. GRW / GRWA kayıtlarına dokunmaz.
    """
    stats = dict(res.get("stats") or {})
    out: Dict[str, Dict] = {}
    reg, reg_done = None, False
    for kind, sha in WIDE_KINDS:
        k = kind.lower()
        if ledger.get_meta(f"params_{k}_sha256") is None:
            ledger.set_meta(f"params_{k}_sha256", sha)
            ledger.set_meta(f"{k}_live_start", asof.isoformat())
        if ledger.get_meta(f"params_{k}_sha256") != sha:
            out[kind] = dict(error=f"{kind}_PARAMS_CHANGED_WITHOUT_PREREGISTRATION")
            continue
        if stats.get("error"):
            out[kind] = dict(deferred=stats["error"])
            continue
        hits = sorted((h for h in res.get("wide") or [] if h.get("kind") == kind), key=lambda h: -float(h.get("key") or 0))
        if not hits:
            out[kind] = dict(hits=0, added=0)
            continue
        if not reg_done:
            reg = _regime_on(src.fetch_bars({"SPY", "^VIX"}, asof - timedelta(days=400), asof), "SPY", asof)
            reg_done = True
        if reg is None:
            out[kind] = dict(hits=len(hits), deferred="SPY_BAR_MISSING")
            continue
        regime = str(reg.get("regime", "UNKNOWN")).upper()
        busy = {t["ticker"] for t in ledger.trades(kind, statuses=("PENDING", "OPEN"))}
        added, counts, deferred = 0, {}, None
        for h in hits:
            why, g = None, {}
            if h["ticker"] in busy:
                why = "TICKER_BUSY"
            else:
                try:
                    g = src.growth_check(h["ticker"], asof)
                except Exception as e:
                    logger.warning("%s growth check failed for %s: %s", kind, h["ticker"], e)
                    deferred = "SEC_UNAVAILABLE"
                    break
                if not g.get("known"):
                    why = "NO_GROWTH_DATA"
                elif not g.get("ok"):
                    why = "GROWTH_FAIL"
                elif regime != rules.PARAMS_GRW["buy_regime"]:
                    why = "NOT_BULL"
            n = ledger.add_trade(dict(
                strategy=kind, ticker=h["ticker"], event_date=asof.isoformat(), signal_date=asof.isoformat(),
                decided_at=_utc_iso(now), key=float(h.get("key") or 0), status="SKIPPED" if why else "PENDING",
                reason=why, late_decision=_late(now, asof), warmup=0,
                details=dict(regime=regime, cap=float(h["cap"]), close=float(h["close"]), signal_low=float(h["low"]),
                             ret_12m=float(h.get("key") or 0), growth=g or None)))
            added += n
            if n and not why:
                busy.add(h["ticker"])
            counts[why or "PENDING"] = counts.get(why or "PENDING", 0) + 1
        out[kind] = dict(hits=len(hits), regime=regime, added=added, **counts)
        if deferred:
            out[kind]["deferred"] = deferred
    return out


# ── Ek AH: DIP (panik dibi) ve PBK (geri çekilme dönüşü) ─────────────────────

DIP_STEP_BUDGET_S = 200           # adım başlamadan önce kalan süre bundan azsa ertele (yedek tetikleyici tamamlar)
PBK_STEP_BUDGET_S = 240


def _lock(ledger: ShadowLedger, name: str, sha: str, asof: date) -> Optional[Dict]:
    """Kural kilidi: ilk koşuda yazılır; sonradan değiştiyse hata sözlüğü döner (yeni kayıt üretilmez)."""
    k = name.lower()
    if ledger.get_meta(f"params_{k}_sha256") is None:
        ledger.set_meta(f"params_{k}_sha256", sha)
        ledger.set_meta(f"{k}_live_start", asof.isoformat())
    if ledger.get_meta(f"params_{k}_sha256") != sha:
        return dict(error=f"{name}_PARAMS_CHANGED_WITHOUT_PREREGISTRATION")
    return None


def dip_universe(ledger: ShadowLedger, src, asof: date) -> Dict:
    """DIP'in büyük şirket listesi: {asof, caps} — defterde saklanır, en çok 7 günde bir Finviz'den yenilenir.

    Yenileme başarısızsa eski liste en çok 21 gün kullanılır (``stale`` işaretiyle); o da yoksa {}.
    """
    p = rules.PARAMS_DIP
    cache = ledger.get_meta("dip_universe") or None
    age = (asof - date.fromisoformat(cache["asof"])).days if cache and cache.get("asof") else None
    if age is not None and 0 <= age < p["universe_refresh_days"] and cache.get("caps"):
        return cache
    fresh = src.mom_universe()                            # aynı sorgu: değer > 10 mlr $, fiyat > 7 $, hacim > 300K
    if fresh:
        cache = dict(asof=asof.isoformat(), caps={t: float(c) for t, c in fresh.items()})
        ledger.set_meta("dip_universe", cache)
        return cache
    if age is not None and 0 <= age <= p["universe_stale_days"] and cache.get("caps"):
        return dict(cache, stale=True)
    return {}


def run_dip(ledger: ShadowLedger, src, asof: date, now: datetime) -> Dict:
    """Ek AH DIP — havuz L'de panik dibi sinyali veren her hisse PENDING (piyasa / büyüme şartı yok). Liste ya da
    seans barları yoksa ``deferred``.

    "Hisse başına tek açık kayıt" burada DEĞİL, giriş günü ``update_trades``'te uygulanır (lab/challengers.simulate:
    önceki işlemin çıkışı yeni girişten önceyse yeni işlem açılır). Tutuş 1–10 seans olduğundan sinyal anında
    "bekliyor / elde" diye elemek, dün girip dün kapanan bir işlemin ertesi günkü sinyalini yanlışlıkla atlatırdı.

    Dönüşteki ``_bars`` (indirilen 13 aylık barlar) yalnız aynı koşudaki PBK içindir; çağıran onu çıkarır.
    """
    err = _lock(ledger, "DIP", rules.PARAMS_DIP_SHA256, asof)
    if err:
        return err
    uni = dip_universe(ledger, src, asof)
    if not uni:
        return dict(deferred="UNIVERSE_UNAVAILABLE")
    res = src.dip_hits(asof, uni["caps"], date.fromisoformat(uni["asof"]))
    stats = dict(res.get("stats") or {})
    out: Dict = dict(universe_asof=uni["asof"], _bars=res.get("bars") or {})
    if uni.get("stale"):
        out["universe_stale"] = True
    if stats.get("error"):
        return dict(out, deferred=stats.pop("error"), **stats)
    hits = sorted(res.get("hits") or [], key=lambda h: -float(h.get("key") or 0))    # en düşük RSI(2) önce
    if not hits:
        return dict(out, hits=0, added=0, **stats)
    regime = None
    try:                                                  # yalnız bilgi (sonradan rejime göre ayırmak için)
        reg = _regime_on(src.fetch_bars({"SPY", "^VIX"}, asof - timedelta(days=400), asof), "SPY", asof)
        regime = None if reg is None else str(reg.get("regime", "UNKNOWN")).upper()
    except Exception:
        logger.exception("DIP: SPY regime note failed")
    rows = [dict(
        strategy="DIP", ticker=h["ticker"], event_date=asof.isoformat(), signal_date=asof.isoformat(),
        decided_at=_utc_iso(now), key=float(h["key"]), status="PENDING", late_decision=_late(now, asof), warmup=0,
        details=dict(rsi2=round(float(h["rsi2"]), 2), close=float(h["close"]), sma200=round(float(h["sma200"]), 4),
                     sma50=round(float(h["sma50"]), 4), cap=float(h["cap"]), regime=regime)) for h in hits]
    return dict(out, hits=len(hits), regime=regime, added=ledger.add_trades(rows), PENDING=len(rows), **stats)


def run_pbk(ledger: ShadowLedger, src, asof: date, now: datetime, have: Optional[Dict] = None) -> Dict:
    """Ek AH PBK — geri çekilme dönüşü + SEC büyüme şartı + SPY rejimi BULL → PENDING; elenenler nedeniyle SKIPPED.

    Düzen GRW ile aynı: rejim BULL değilken SEC'e gidilmez (NOT_BULL); Finviz, SPY barı ya da SEC yoksa ``deferred``.
    ``have``: aynı koşuda DIP'in indirdiği barlar (yeniden indirilmez).
    """
    p = rules.PARAMS_PBK
    err = _lock(ledger, "PBK", rules.PARAMS_PBK_SHA256, asof)
    if err:
        return err
    res = src.pbk_hits(asof, have)
    stats = dict(res.get("stats") or {})
    if stats.get("error"):
        return dict(deferred=stats.pop("error"), **stats)
    hits = sorted(res.get("hits") or [], key=lambda h: -float(h.get("key") or 0))
    if not hits:
        return dict(hits=0, added=0, **stats)
    reg = _regime_on(src.fetch_bars({"SPY", "^VIX"}, asof - timedelta(days=400), asof), "SPY", asof)
    if reg is None:
        return dict(hits=len(hits), deferred="SPY_BAR_MISSING", **stats)
    regime = str(reg.get("regime", "UNKNOWN")).upper()
    busy = {t["ticker"] for t in ledger.trades("PBK", statuses=("PENDING", "OPEN"))}
    rows, counts, deferred = [], {}, None
    for h in hits:
        why, g = None, {}
        if regime != p["buy_regime"]:
            why = "NOT_BULL"
        elif h["ticker"] in busy:
            why = "TICKER_BUSY"
        else:
            try:
                g = src.growth_check(h["ticker"], asof)
            except Exception as e:                        # SEC'e ulaşılamadı → yanlış "veri yok" yazma, ertele
                logger.warning("PBK growth check failed for %s: %s", h["ticker"], e)
                deferred = "SEC_UNAVAILABLE"
                break
            if not g.get("known"):
                why = "NO_GROWTH_DATA"
            elif not g.get("ok"):
                why = "GROWTH_FAIL"
        rows.append(dict(
            strategy="PBK", ticker=h["ticker"], event_date=asof.isoformat(), signal_date=asof.isoformat(),
            decided_at=_utc_iso(now), key=float(h.get("key") or 0), status="SKIPPED" if why else "PENDING",
            reason=why, late_decision=_late(now, asof), warmup=0,
            details=dict(regime=regime, cap=float(h["cap"]), close=float(h["close"]), signal_low=float(h["low"]),
                         ret_12m=float(h.get("key") or 0), growth=g or None)))
        if not why:
            busy.add(h["ticker"])
        counts[why or "PENDING"] = counts.get(why or "PENDING", 0) + 1
    out = dict(hits=len(hits), regime=regime, added=ledger.add_trades(rows), **stats, **counts)
    if deferred:
        out["deferred"] = deferred
    return out


def run_grw_reading(ledger: ShadowLedger, src, asof: date, now: datetime, deadline: float = None) -> Optional[Dict]:
    """Ek Y: bu seansın PENDING GRW kayıtlarına okuma notu (AL / ATLA). Kuralı DEĞİŞTİRMEZ, yalnız kayda yazar.

    Okunamayan kayıt sonraki koşuda yeniden denenir; açılıştan sonra yazılan okuma ``late`` (değerlendirmeye girmez).
    """
    fn = getattr(src, "read_signal", None)
    if fn is None:
        return None
    todo = [t for t in ledger.trades("GRW", statuses=("PENDING",)) if t["signal_date"] == asof.isoformat()
            and ((t.get("details") or {}).get("reading") or {}).get("status") != "OK"]
    stats: Dict = dict(todo=len(todo), ok=0)
    for t in todo:
        if deadline and _time.monotonic() > deadline:
            stats["deadline"] = True
            break
        det = dict(t.get("details") or {})
        try:
            r = dict(fn(t["ticker"], asof, det, now))
        except Exception as e:
            logger.warning("GRW reading failed for %s: %s", t["ticker"], e)
            r = dict(status="ERROR", error=str(e)[:200])
        r.update(read_at=_utc_iso(now), late=_late(now, asof))
        det["reading"] = r
        ledger.update_trade(t["id"], {"details": det})
        k = "ok" if r.get("status") == "OK" else str(r.get("status") or "ERROR")
        stats[k] = stats.get(k, 0) + 1
    return stats


def _index_ret(frame: Optional[pd.DataFrame], entry: date, exit_: date, exit_field: str = "Close") -> Optional[float]:
    """Endeksin giriş açılışından çıkış gününün ``exit_field`` fiyatına getirisi (%)."""
    if frame is None:
        return None
    try:
        a = float(frame.loc[pd.Timestamp(entry), "Open"])
        b = float(frame.loc[pd.Timestamp(exit_), exit_field])
        return round(100 * (b / a - 1), 4) if np.isfinite(a) and np.isfinite(b) and a > 0 else None
    except KeyError:
        return None


# ── Açık işlemlerin güncellenmesi ────────────────────────────────────────────

def update_trades(ledger: ShadowLedger, src, asof: date) -> Dict:
    # MOM'un çıkışı aylık sıraya bağlı (plan_trade ile hesaplanamaz) → update_mom
    active = [t for t in ledger.trades(statuses=("PENDING", "OPEN")) if t["strategy"] != "MOM"]
    if not active:
        return dict(active=0)
    first = min(date.fromisoformat(t["signal_date"]) for t in active)
    start = _start_before(first)
    bars = src.fetch_bars({t["ticker"] for t in active} | {"IWM", "SPY"}, start, asof)
    iwm = _frame(bars, "IWM", start, asof)
    spy = _frame(bars, "SPY", start, asof)                # GRW'nin kıyas endeksi (Ek W)
    all_rows = ledger.trades(statuses=("OPEN", "CLOSED"))
    busy: Dict[tuple, List[tuple]] = {}
    for t in all_rows:
        if t.get("entry_date"):
            busy.setdefault((t["strategy"], t["ticker"]), []).append(
                (t["id"], t["entry_date"], t.get("exit_date") or "9999-12-31"))
    counts = dict(active=len(active), opened=0, closed=0, skipped=0, pending=0)
    for t in sorted(active, key=lambda r: (r["signal_date"], -(r.get("key") or 0))):
        frame = _frame(bars, t["ticker"], start, asof)
        if frame is None:
            counts["pending"] += 1
            continue
        grw = t["strategy"] in rules.GRW_FAMILY           # çıkışı SMA50'ye bağlı → kendi planı (Ek W / AE / AF / AH)
        dip = t["strategy"] == "DIP"                      # Ek AH: çıkış kapanış > SMA5 ya da 10. seans; kıyas SPY
        sig_day = date.fromisoformat(t["signal_date"])
        plan = (rules.grw_plan(frame, sig_day) if grw else rules.dip_plan(frame, sig_day) if dip
                else rules.plan_trade(frame, sig_day, t["strategy"]))
        if plan["status"] == "PENDING":
            counts["pending"] += 1
            continue
        if plan["status"] == "SKIPPED":
            ledger.update_trade(t["id"], dict(status="SKIPPED", reason=plan["reason"]))
            counts["skipped"] += 1
            continue
        entry = plan["entry_day"].isoformat()
        if t["status"] == "PENDING":
            # lab simulate: hissede açık pozisyon varken (önceki çıkış ≥ yeni giriş) yeni giriş yok
            clash = [b for b in busy.get((t["strategy"], t["ticker"]), [])
                     if b[0] != t["id"] and b[1] <= entry <= b[2]]
            if clash:
                ledger.update_trade(t["id"], dict(status="SKIPPED", reason="TICKER_BUSY"))
                counts["skipped"] += 1
                continue
            counts["opened"] += 1
        path = _path(frame, plan)
        upd = dict(entry_date=entry, entry_price=round(plan["entry_price"], 4),
                   atr=None if plan.get("atr") is None else round(plan["atr"], 4),
                   stop=None if plan["stop"] is None else round(plan["stop"], 4),       # H6: stop yok
                   bars=plan["bars"], mark_price=round(plan["mark_price"], 4),
                   mark_date=plan["mark_day"].isoformat(), ret_pct=round(plan["ret_pct"], 4),
                   details=dict(t.get("details") or {}, path=path))
        if plan["status"] == "CLOSED":
            upd.update(status="CLOSED", exit_date=plan["exit_day"].isoformat(),
                       exit_price=round(plan["exit_price"], 4), exit_reason=plan["exit_reason"],
                       net_pct=round(plan["ret_pct"] - (rules.FAMILY_PARAMS[t["strategy"]]["cost_pct"] if grw
                                                        else rules.PARAMS_DIP["cost_pct"] if dip
                                                        else rules.C["cost_pct"]), 4),
                       iwm_ret=(_index_ret(spy, plan["entry_day"], plan["exit_day"],
                                           "Open" if plan["at_open"] else "Close")
                                if grw or dip else _iwm_ret(iwm, plan["entry_day"], plan["exit_day"])))
            counts["closed"] += 1
        else:
            upd.update(status="OPEN")
        ledger.update_trade(t["id"], upd)
        busy.setdefault((t["strategy"], t["ticker"]), []).append(
            (t["id"], entry, upd.get("exit_date") or "9999-12-31"))
    return counts


def _path(frame: pd.DataFrame, plan: Dict) -> List[list]:
    """Portföy değerlemesi için günlük kapanış yolu; çıkış günü çıkış fiyatıyla."""
    seg = frame["Close"].loc[pd.Timestamp(plan["entry_day"]):pd.Timestamp(plan["mark_day"])]
    path = [[d.date().isoformat(), float(c)] for d, c in seg.items() if np.isfinite(c)]
    if plan["status"] == "CLOSED" and path:
        path[-1][1] = float(plan["exit_price"])
    return path


def _iwm_ret(iwm: Optional[pd.DataFrame], entry: date, exit_: date) -> Optional[float]:
    if iwm is None:
        return None
    try:
        o = float(iwm.loc[pd.Timestamp(entry), "Open"])
        c = float(iwm.loc[pd.Timestamp(exit_), "Close"])
        return round(100 * (c / o - 1), 4) if np.isfinite(o) and np.isfinite(c) and o > 0 else None
    except KeyError:
        return None


# ── Rapor ───────────────────────────────────────────────────────────────────

def build_report(ledger: ShadowLedger, src, asof: date) -> Dict:
    live_start = date.fromisoformat(ledger.get_meta("live_start"))
    sessions = rules.sessions_between(live_start, asof)
    iwm_bh = None
    try:
        bars = src.fetch_bars({"IWM"}, live_start - timedelta(days=7), asof)
        f = _frame(bars, "IWM", live_start, asof)
        if f is not None and f["Open"].notna().any():
            iwm_bh = 100 * (float(f["Close"].dropna().iloc[-1]) / float(f["Open"].dropna().iloc[0]) - 1)
    except Exception:
        logger.exception("IWM buy-hold failed")
    trades = ledger.trades()
    strategies = {s: strategy_report(s, trades, sessions, live_start, asof, iwm_bh) for s in ("H5", "H4")}
    h6_start = ledger.get_meta("h6_live_start")
    h6s_start = ledger.get_meta("h6s_live_start")
    if h6s_start:
        d6s = date.fromisoformat(h6s_start)
        strategies["H6S"] = strategy_report("H6S", trades, rules.sessions_between(d6s, asof), d6s, asof,
                                            iwm_bh if d6s == live_start else _buy_hold(src, "IWM", d6s, asof))
    h6sr_start = ledger.get_meta("h6sr_live_start")
    if h6sr_start:                                        # Ek Q: kazananı koştur, H6S ile yan yana
        dr = date.fromisoformat(h6sr_start)
        strategies["H6SR"] = strategy_report("H6SR", trades, rules.sessions_between(dr, asof), dr, asof,
                                             iwm_bh if dr == live_start else _buy_hold(src, "IWM", dr, asof))
    mom_start = ledger.get_meta("mom_live_start")
    if mom_start:                                         # Ek U: lider rotasyonu; kıyas endeksi SPY
        dm = date.fromisoformat(mom_start)
        strategies["MOM"] = strategy_report("MOM", trades, rules.sessions_between(dm, asof), dm, asof,
                                            _buy_hold(src, "SPY", dm, asof))
    grw_start = ledger.get_meta("grw_live_start")
    if grw_start:                                         # Ek W: büyüme + kırılım; kıyas endeksi SPY
        dg = date.fromisoformat(grw_start)
        strategies["GRW"] = strategy_report("GRW", trades, rules.sessions_between(dg, asof), dg, asof,
                                            _buy_hold(src, "SPY", dg, asof))
    for name in ("GRWA", "SML", "THR", "PBK", "DIP"):     # Ek AE / AF / AH: yalnız gölgedeki kurallar; kıyas SPY
        s0 = ledger.get_meta(f"{name.lower()}_live_start")
        if s0:
            da = date.fromisoformat(s0)
            strategies[name] = strategy_report(name, trades, rules.sessions_between(da, asof), da, asof,
                                               _buy_hold(src, "SPY", da, asof))
    champion = None
    if h6_start:
        h6_d = date.fromisoformat(h6_start)
        h6_bh = _buy_hold(src, "IWM", h6_d, asof) if h6_d != live_start else iwm_bh
        strategies["H6"] = strategy_report("H6", trades, rules.sessions_between(h6_d, asof), h6_d, asof, h6_bh)
        try:   # aynı dönemde canlı ürünün kendi paper işlemleri, aynı 50 bps maliyetle
            rows = src.champion_trades(h6_d)
            # Ek H ileri ölçümü: her işlem giriş öncesi seyreltme başvurusuna göre BİR KEZ işaretlenir.
            flags = ledger.get_meta("champion_dilution", {}) or {}
            new = [r for r in rows if str(r.get("id")) not in flags]
            if new:
                try:
                    flags.update(src.dilution_flags(new))
                    ledger.set_meta("champion_dilution", flags)
                except Exception:
                    logger.exception("Champion dilution flags failed")
            champion = champion_report(rows, since=h6_start, flags=flags)
        except Exception:
            logger.exception("Champion report failed")
    return dict(asof=asof.isoformat(), live_start=live_start.isoformat(),
                params_sha256=rules.PARAMS_SHA256, params_h6_sha256=rules.PARAMS_H6_SHA256,
                params_mom_sha256=rules.PARAMS_MOM_SHA256, params_grw_sha256=rules.PARAMS_GRW_SHA256,
                strategies=strategies, champion=champion, reading=reading_report(trades))


def _buy_hold(src, ticker: str, start: date, asof: date) -> Optional[float]:
    try:
        bars = src.fetch_bars({ticker}, start - timedelta(days=7), asof)
        f = _frame(bars, ticker, start, asof)
        if f is not None and f["Open"].notna().any():
            return 100 * (float(f["Close"].dropna().iloc[-1]) / float(f["Open"].dropna().iloc[0]) - 1)
    except Exception:
        logger.exception("%s buy-hold failed", ticker)
    return None


# ── Sağlık: son koşu tam mı, zamanında mı, kaçırılan seans var mı ────────────

def _run_issues(lr: Dict) -> List[str]:
    """Son koşuyu "tam" saymayı engelleyen sorunlar (boş liste = tam ve temiz)."""
    issues: List[str] = []
    for k in ("error", "universe_error", "report_error"):
        if lr.get(k):
            issues.append(f"{k}: {lr[k]}")
    for k in ("H6", "H6S", "H6SR", "H5", "H4", "MOM", "GRW", "GRWA", "SML", "THR", "DIP", "PBK", "update"):
        v = lr.get(k)
        if v is None:
            issues.append(f"{k}: MISSING")
        elif isinstance(v, dict):
            if v.get("error"):
                issues.append(f"{k}: {v['error']}")
            if v.get("deferred"):                         # ör. IWM barı gecikti → karar ertelendi
                issues.append(f"{k}: {v['deferred']}")
    h6 = lr.get("H6")
    if isinstance(h6, dict) and h6.get("fetched") and not h6.get("current_bar"):
        issues.append("H6: NO_CURRENT_BARS")              # veri henüz gelmemiş → sonraki koşu karar verir
    h4 = lr.get("H4")
    if isinstance(h4, dict) and len(h4.get("pending_days") or []) > len(h4.get("processed") or []):
        issues.append("H4: BACKLOG")                      # koşu başına 1 gün → birikim sonraki koşuda erir
    return issues


# Yalnız karar günü ``asof`` olan adımlar. H4 (kendi birikim takvimi), okuma notu, güncelleme ve rapor her koşuda koşar.
KEEP_STEPS = ("H6", "H6S", "H6SR", "H5", "MOM", "GRW", "GRWA", "SML", "THR", "DIP", "PBK")


def _clean_steps(prev: Dict) -> Dict[str, Dict]:
    """Önceki koşunun (aynı seans) hatasız ve ertelenmemiş adımları — yedek koşu bunları yeniden koşmaz.

    "Temiz" tanımı sağlık kontrolüyle aynı (``_run_issues``): yedek koşu yalnız eksik / hatalı / ertelenmiş adımı
    tamamlar. Neden: (1) süre bütçesiyle ertelenen adım, her şeyi baştan koşan yedekte yine sığmazdı;
    (2) 2026-12-07: iki yeni kural eksik diye yeniden koşan yedek, cuma akşamı temiz bitmiş GRW ailesini de
    yeniden sorguladı, geç sorgu Finviz'in satır sınırına takıldı ve temiz kaydın yerine "evren alınamadı" yazdı.
    """
    if not isinstance(prev, dict) or prev.get("error"):
        return {}
    bad = {i.split(":")[0] for i in _run_issues(prev)}
    return {k: prev[k] for k in KEEP_STEPS if isinstance(prev.get(k), dict) and k not in bad}


def run_health(ledger: ShadowLedger, now: Optional[datetime] = None) -> Dict:
    """Gölge koşusunun sağlığı — sayfadaki uyarı ve yedek tetikleyicilerin "gerekirse koş" kararı.

    ``complete``: en yeni tamamlanmış seans için hatasız, eksiksiz bir koşu var (yeniden koşmak
    bilgi eklemez). ``overdue_sessions``: karar son tarihi (girişin 09:30 ET açılışı) geçtiği halde
    hiç koşu görmemiş seans sayısı — 0'dan büyükse ileri test o günleri sessizce kaybetmiştir.
    """
    now = (now or datetime.now(tz=NY)).astimezone(NY)
    expected = last_completed_session(now)
    due = expected if _entry_open(expected) <= now else prev_trading_day(expected)
    lr = ledger.get_meta("last_run") or None
    last = date.fromisoformat(lr["asof"]) if isinstance(lr, dict) and lr.get("asof") else None
    issues = _run_issues(lr) if last else ["NEVER_RAN"]
    on_time = None
    first = (lr.get("first_decided_at") or lr.get("decided_at")) if last else None
    if first:
        # Zamanında = seansın ilk koşusu açılıştan önce VE o seansın hiçbir kararı geç yazılmadı.
        # Yedek koşu (ör. eksik kalan bir adım için) sonradan geç bir karar yazdıysa GEÇ sayılır.
        decided = datetime.fromisoformat(str(first).replace("Z", "+00:00"))
        late = ledger.late_count(last.isoformat()) > 0    # tek sayım sorgusu (defterin tamamı okunmaz)
        on_time = decided <= _entry_open(last) and not late
    return dict(
        expected_asof=expected.isoformat(),
        last_asof=last.isoformat() if last else None,
        decided_at=lr.get("decided_at") if last else None,
        first_decided_at=first,
        next_deadline=_utc_iso(_entry_open(expected)),
        overdue_sessions=len([s for s in rules.sessions_between(last, due) if s > last]) if last else None,
        complete=bool(last == expected and not issues),
        on_time=on_time,
        issues=issues,
    )


# ── Giriş noktası ───────────────────────────────────────────────────────────

def run_shadow_daily(now: Optional[datetime] = None, ledger: Optional[ShadowLedger] = None,
                     src=None, time_budget_s: int = 780, if_needed: bool = False) -> Dict:
    """Günlük gölge koşusu. ``if_needed=True`` (yedek tetikleyiciler): en yeni seans için tam ve
    temiz bir koşu zaten varsa hiçbir şey yapmadan döner — ``last_run`` o gerçek koşu olarak kalır.
    Koşu eksikse yalnız eksik / hatalı / ertelenmiş adımları koşar; aynı seansta temiz bitmiş adımın
    sonucu ``kept=True`` ile aynen taşınır (``_clean_steps``). Elle tetikleme her adımı baştan koşar."""
    if src is None:
        from . import sources as src
    ledger = ledger or ShadowLedger()
    now = (now or datetime.now(tz=NY)).astimezone(NY)
    if if_needed:
        health = run_health(ledger, now)
        if health["complete"]:
            return dict(skipped="ALREADY_COMPLETE", asof=health["expected_asof"], health=health)
    deadline = _time.monotonic() + time_budget_s
    asof = last_completed_session(now)
    today_et = now.date()
    if not ledger.get_meta("live_start"):
        ledger.set_meta("live_start", asof.isoformat())
        ledger.set_meta("params_sha256", rules.PARAMS_SHA256)
    prev = ledger.get_meta("last_run") or {}
    first = (prev.get("first_decided_at") or prev.get("decided_at")) if prev.get("asof") == asof.isoformat() else None
    # decided_at = bu koşunun zamanı; first_decided_at = bu seans için ilk koşunun zamanı (yedek koşu ezmez)
    out: Dict = dict(asof=asof.isoformat(), decided_at=_utc_iso(now), first_decided_at=first or _utc_iso(now),
                     params_sha256=rules.PARAMS_SHA256)
    keep = _clean_steps(prev) if (if_needed and prev.get("asof") == asof.isoformat()) else {}

    def kept(*names: str) -> bool:
        """Bu adımların hepsi bu seansta zaten temiz bittiyse sonuçlarını taşı (yeniden sorgu / indirme yok)."""
        if not all(n in keep for n in names):
            return False
        for n in names:
            out[n] = dict(keep[n], kept=True)
        return True

    if ledger.get_meta("params_sha256") != rules.PARAMS_SHA256:
        # Kurallar ön kayıttan saptıysa yeni sinyal ÜRETME (yalnız açıkları güncelle).
        out["error"] = "PARAMS_CHANGED_WITHOUT_PREREGISTRATION"
        universe = None
    else:
        try:
            universe = src.candidate_universe()
        except Exception as e:
            logger.exception("Shadow: universe fetch failed")
            out["universe_error"] = str(e)
            universe = None
    vce = None
    if not kept("H6", "H6S", "H6SR"):
        try:                              # H6 kendi kilidiyle; aday evrenine (CANDIDATE) muhtaç değil
            vce = src.live_vce_hits(asof)
            out["H6"] = run_h6(ledger, src, asof, now, vce)
        except Exception as e:
            logger.exception("Shadow H6 failed")
            out["H6"] = dict(error=str(e))
    if vce is not None:
        try:                              # aynı isabetler + küçük hisse piyasa freni (Ek J2)
            out["H6S"] = run_h6s(ledger, src, asof, now, vce)
        except Exception as e:
            logger.exception("Shadow H6S failed")
            out["H6S"] = dict(error=str(e))
        try:                              # Ek Q: aynı isabetler + aynı fren, kazananı koşturan çıkış
            out["H6SR"] = run_h6s(ledger, src, asof, now, vce, name="H6SR")
        except Exception as e:
            logger.exception("Shadow H6SR failed")
            out["H6SR"] = dict(error=str(e))
    h5_kept = kept("H5")
    if universe:
        for name, fn in (("H5", lambda: run_h5(ledger, src, universe, asof, now)),
                         ("H4", lambda: run_h4(ledger, src, universe, today_et, now, deadline=deadline))):
            if name == "H5" and h5_kept:
                continue
            try:
                out[name] = fn()
            except Exception as e:
                logger.exception("Shadow %s failed", name)
                out[name] = dict(error=str(e))
    if not kept("MOM"):
        try:                              # Ek U: aylık lider rotasyonu (yalnız ay sonu seansı için karar)
            out["MOM"] = run_mom(ledger, src, asof, now)
        except Exception as e:
            logger.exception("Shadow MOM failed")
            out["MOM"] = dict(error=str(e))
    if not kept("GRW", "GRWA", *(k for k, _ in WIDE_KINDS)):   # dördü tek sorguyu paylaşır: ya hepsi taşınır ya hepsi koşar
        grw_res = None
        try:                              # Ek W: büyüme + kırılım (havuz G, SEC büyüme verisi, SPY rejimi)
            grw_res = src.grw_hits(asof)  # tek sorgu: GRW ve rakibi GRWA aynı kırılımları kullanır
            out["GRW"] = run_grw(ledger, src, asof, now, res=grw_res)
        except Exception as e:
            logger.exception("Shadow GRW failed")
            out["GRW"] = dict(error=str(e))
        try:                              # Ek AE: aynı kırılımlar, piyasa şartı olmadan (yalnız kayıt)
            out["GRWA"] = (run_grwa(ledger, src, asof, now, res=grw_res) if grw_res is not None
                           else dict(error="GRW_HITS_UNAVAILABLE"))
        except Exception as e:
            logger.exception("Shadow GRWA failed")
            out["GRWA"] = dict(error=str(e))
        try:                              # Ek AF: aynı sorgudan küçük şirket kırılımı + hacimli sıçrama (yalnız kayıt)
            out.update(run_wide(ledger, src, asof, now, grw_res) if grw_res is not None
                       else {k: dict(error="GRW_HITS_UNAVAILABLE") for k, _ in WIDE_KINDS})
        except Exception as e:
            logger.exception("Shadow wide failed")
            out.update({k: dict(error=str(e)) for k, _ in WIDE_KINDS})
    # Ek AH: zayıflığı alan iki kural. Kendi sorguları ve indirmeleri var → süre bütçesi yetmiyorsa ertelenir
    # (sağlık "eksik" → yedek tetikleyici açılıştan önce tamamlar); diğer kuralların zamanlaması değişmez.
    weak_bars: Dict = {}
    for name, need, fn in (("DIP", DIP_STEP_BUDGET_S, lambda: run_dip(ledger, src, asof, now)),
                           ("PBK", PBK_STEP_BUDGET_S, lambda: run_pbk(ledger, src, asof, now, weak_bars))):
        if kept(name):
            continue
        t0 = _time.monotonic()
        if t0 + need > deadline:
            out[name] = dict(deferred="TIME_BUDGET")
            continue
        try:
            r = fn()
            weak_bars.update(r.pop("_bars", None) or {})
            out[name] = dict(r, elapsed_s=round(_time.monotonic() - t0, 1))
        except Exception as e:
            logger.exception("Shadow %s failed", name)
            out[name] = dict(error=str(e))
    weak_bars.clear()
    try:                                  # Ek Y: okuma notu (yalnız kayıt; sağlık kontrolüne girmez)
        out["GRW_READ"] = run_grw_reading(ledger, src, asof, now, deadline=deadline)
    except Exception as e:
        logger.exception("Shadow GRW reading failed")
        out["GRW_READ"] = dict(error=str(e))
    try:
        upd = update_trades(ledger, src, asof)
        upd["mom"] = update_mom(ledger, src, asof)
        out["update"] = upd
    except Exception as e:
        logger.exception("Shadow update failed")
        out["update"] = dict(error=str(e))
    try:
        report = build_report(ledger, src, asof)
        ledger.set_meta("report", report)
        out["gate"] = {s: r["gate"]["status"] for s, r in report["strategies"].items()}
    except Exception as e:
        logger.exception("Shadow report failed")
        out["report_error"] = str(e)
    out["elapsed_s"] = round(_time.monotonic() - (deadline - time_budget_s), 1)
    ledger.set_meta("last_run", out)
    return out
