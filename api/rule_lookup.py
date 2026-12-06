"""Hisse Sorgula: bir hisseyi gölgedeki 12 kurala sor. Yalnız okur — deftere kayıt YAZMAZ, işlem açmaz.

Her kural gece koşusundaki AYNI fonksiyonlarla değerlendirilir:
  kırılım → ``SmallCapSignals.check_vce_breakout``      sıçrama → ``rules.check_thrust``
  geri çekilme dönüşü → ``rules.pullback_facts``         panik dibi → ``rules.dip_facts``
  boyut   → ``rules.grw_pool`` / ``pool_member`` / ``mom_facts``
  büyüme  → ``sources.growth_check`` (SEC)              piyasa  → ``runner._regime_on`` (SPY) / ``_small_cap_regime`` (IWM)

Gece koşusundan bilinen farklar (ekranda da yazılır):
  - Piyasa değeri Finviz yerine Yahoo'dan gelir (hisse sayısı × kapanış); sınıra yakın şirketlerde fark edebilir.
  - Ana kuralın Finviz ön elemesi uygulanmaz (kırılım şartı onu kapsar).
  - İçeriden alım (H4) tek hisseden sorgulanmaz: her gece taranan bildirimlerin defterdeki kaydı okunur.
  - Lider rotasyonu (MOM) sıralaması ~860 hisse arasında ay sonunda yapılır; burada yalnız adaylık görünür.
  - Aynı hisse zaten eldeyse / nakit yetmezse kural almaz; bu sorgu hesabın o anki durumuna bakmaz.

``evaluate`` saftır (ağ yok); ``lookup`` veriyi toplar ve ona verir.
"""
from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

LIVE_BARS = 126          # gece taraması 6 aylık barla çalışır; kırılım ve sıçrama aynı pencereyle sorulur
HISTORY_DAYS = 420       # 12 aylık getiri, 200 günlük ortalama ve MOM skoru için
ORDER = ("GRW", "GRWA", "THR", "SML", "PBK", "H6", "H6S", "H6SR", "H5", "H4", "MOM", "DIP")

_FILTER_TR = {
    "price": "fiyat eski kuralların aralığında değil",
    "market_cap": "şirket boyutu eski kuralların aralığında değil (250 milyon – 10 milyar $)",
    "dollar_volume": "günlük işlem hacmi yetersiz",
    "atr_percent": "oynaklık eski kuralların aralığında değil",
    "float": "halka açık pay sayısı uygun değil",
    "earnings": "bilanço açıklaması çok yakın (ya da tarihi bilinmiyor)",
}


def _step(label: str, ok: Optional[bool], detail: str = "") -> Dict:
    """ok: True tuttu · False tutmadı · None bilinmiyor (veri alınamadı)."""
    return dict(label=label, ok=ok, detail=detail)


def _verdict(steps: List[Dict]) -> str:
    if any(s["ok"] is False for s in steps):
        return "NO"
    if any(s["ok"] is None for s in steps):
        return "UNKNOWN"
    return "BUY"


def _usd_m(v: Optional[float]) -> str:
    if v is None or not np.isfinite(v):
        return "bilinmiyor"
    return f"{v / 1e9:.1f} milyar $" if v >= 1e9 else f"{v / 1e6:.0f} milyon $"


def _breakout_detail(passed: bool, reason: str, m: Dict, close: float) -> str:
    if passed:
        return (f"sıkışma var; kapanış ${close:.2f} 20 günlük zirveyi (${m.get('breakout_level', 0):.2f}) aştı; "
                f"hacim normalin {m.get('rvol_50', 0):.1f} katı")
    r = str(reason or "")
    if r.startswith("No squeeze"):
        return f"sıkışma yok: son oynaklık normalinin %{100 * m.get('squeeze_ratio', 0):.0f}'i (%80'in altı gerekir)"
    if r.startswith("No breakout"):
        return f"kırılım yok: kapanış ${close:.2f}, 20 günlük zirve ${m.get('breakout_level', 0):.2f}"
    if r.startswith("Red/flat"):
        return "kırılım günü yükselişle kapanmadı"
    if r.startswith("Below MA50"):
        return "kapanış 50 günlük ortalamanın altında"
    if r.startswith("Hacimsiz"):
        return f"hacim yetersiz: normalin {m.get('rvol_50', 0):.1f} katı (en az 1.5 gerekir)"
    if "Insufficient" in r or "unavailable" in r:
        return "yeterli fiyat geçmişi yok"
    return r or "kırılım yok"


def _thrust_detail(live: pd.DataFrame) -> str:
    c, v, h = (live[k].astype(float) for k in ("Close", "Volume", "High"))
    if len(c) < 51:
        return "yeterli fiyat geçmişi yok"
    gain = 100 * (c.iloc[-1] / c.iloc[-2] - 1) if c.iloc[-2] > 0 else float("nan")
    rvol = v.iloc[-1] / v.iloc[-50:].mean() if v.iloc[-50:].mean() > 0 else float("nan")
    top = h.iloc[-21:-1].max()
    return (f"günlük değişim %{gain:+.1f} (en az +10), hacim normalin {rvol:.1f} katı (en az 3), "
            f"kapanış ${c.iloc[-1]:.2f} / 20 günlük zirve ${top:.2f}")


def _pullback_detail(pb: Dict, vce: bool, thr: bool) -> str:
    """Geri çekilme dönüşü: hangi parça tutmadı, rakamlarıyla (``rules.pullback_facts``)."""
    if pb.get("short_history"):
        return "bir yıllık fiyat geçmişi yok"
    if vce or thr:
        return "aynı gün kırılım ya da sıçrama kuralı tetiklendi; geri çekilme sayılmaz"
    if not pb["uptrend"]:
        return (f"yükselen eğilim yok: kapanış ${pb['close']:.2f}, 50 günlük ortalama ${pb['sma50']:.2f}, "
                f"200 günlük ortalama ${pb['sma200']:.2f} (kapanış ve 50 günlük, 200 günlüğün üstünde olmalı; "
                f"50 günlük yükseliyor olmalı)")
    if not pb["near_high"]:
        return f"bir yıllık zirvesinin (${pb['high252']:.2f}) %25'inden fazla altında"
    if not pb["pulled_back"]:
        return (f"yeterli geri çekilme yok: son 5 günün dibi ${pb['low5']:.2f}; 20 günlük zirvenin "
                f"(${pb['prior20_high']:.2f}) en az %8 altına ve 50 günlük ortalamanın (${pb['sma50']:.2f}) yakınına inmeli")
    if not pb["reversal"]:
        return (f"dönüş günü değil: kapanış ${pb['close']:.2f}, dünkü en yüksek ${pb['prev_high']:.2f}, "
                f"hacim normalin {pb['rvol']:.1f} katı (en az 1 gerekir)")
    return (f"eğilim yukarı; son 5 günün dibi ${pb['low5']:.2f} (20 günlük zirve ${pb['prior20_high']:.2f}); bugün dünkü "
            f"en yükseğin (${pb['prev_high']:.2f}) üstünde kapandı, hacim normalin {pb['rvol']:.1f} katı")


def _last_signal(live: pd.DataFrame, fn, lookback: int = 10) -> Optional[str]:
    """Son ``lookback`` seansta (bugün hariç) ``fn`` sinyali verdiği en yeni gün. Kural yalnız sinyalin ertesi
    açılışında alır; geçmiş sinyal alım demek değildir, yalnız bilgi."""
    for k in range(1, lookback + 1):
        past = live.iloc[:-k]
        if len(past) < 55:
            break
        try:
            if fn(past):
                return pd.Timestamp(past["Date"].iloc[-1]).date().isoformat()
        except Exception:
            break
    return None


def _growth_step(g: Optional[Dict]) -> Dict:
    label = "Satış en az %25 büyümüş, net sonuç iyileşmiş"
    if g is None:
        return _step(label, None, "bilanço verisine (SEC) şu an ulaşılamadı")
    if not g.get("known"):
        return _step(label, False, "SEC'te güncel bilanço verisi yok (yabancı şirket ya da eski veri)")
    sg, ni, prev = g.get("sales_growth_pct"), g.get("ni"), g.get("ni_prev")
    parts = [f"{g.get('quarter_end', '?')} çeyreği"]
    if sg is not None:
        parts.append(f"satış %{sg:+.1f}")
    if ni is not None and prev is not None:
        parts.append(f"net sonuç {_usd_m(ni) if ni >= 0 else '−' + _usd_m(-ni)} "
                     f"(bir yıl önce {_usd_m(prev) if prev >= 0 else '−' + _usd_m(-prev)})")
    return _step(label, bool(g.get("ok")), ", ".join(parts))


def _regime_step(regime: Optional[str], index: str) -> Dict:
    name = "Piyasa (SPY) yükselişte" if index == "SPY" else "Küçük şirket endeksi (IWM) düşüşte değil"
    if regime is None:
        return _step(name, None, "endeks verisi güncel değil")
    tr = {"BULL": "yükseliş", "CAUTION": "temkinli", "BEAR": "düşüş"}.get(regime, regime)
    ok = regime == "BULL" if index == "SPY" else regime != "BEAR"
    extra = " (temkinli piyasada en çok 1 pozisyon)" if index == "IWM" and regime == "CAUTION" else ""
    return _step(name, ok, f"şu an: {tr}{extra}")


def evaluate(ticker: str, asof: date, bars: pd.DataFrame, shares: Optional[float], growth: Optional[Dict],
             spy: Optional[str], iwm: Optional[str], earnings: Optional[List[Dict]],
             old_filters: Optional[Dict], ledger_rows: List[Dict]) -> Dict:
    """Tek hisse, ``asof`` seansı itibarıyla 12 kural. ``bars``: Date/Open/High/Low/Close/Volume, son barı ``asof``.

    ``growth``: ``sources.growth_check`` çıktısı (None = SEC'e ulaşılamadı). ``earnings``: ``sources.earnings_rows``
    (None = alınamadı). ``old_filters``: {ok, failed} eski kuralların sert filtreleri (None = hesaplanamadı).
    ``ledger_rows``: bu hissenin gölge defterindeki kayıtları.
    """
    from swing_trader.shadow import rules
    from swing_trader.shadow.runner import _frame
    from swing_trader.small_cap.signals import SmallCapSignals

    bars = bars.dropna(subset=["Close"]).sort_values("Date").reset_index(drop=True)
    live = bars.tail(LIVE_BARS).reset_index(drop=True)
    close = float(live["Close"].iloc[-1])
    low = float(live["Low"].iloc[-1])
    cap = float(shares) * close if shares else None
    c = bars["Close"].astype(float)
    ret_12m = float(c.iloc[-1] / c.iloc[-253] - 1) if len(c) > 252 and c.iloc[-253] > 0 else None

    vce, why, m = SmallCapSignals().check_vce_breakout(live)
    last_bar = pd.Timestamp(live["Date"].iloc[-1]).date()
    vce = bool(vce)
    thr = (not vce) and bool(rules.check_thrust(live))
    ok_g, facts = rules.grw_pool(live, cap)
    ok_s, _ = rules.grw_pool(live, cap, rules.PARAMS_SML)
    liq = f"piyasa değeri {_usd_m(cap)}, fiyat ${close:.2f}, günlük işlem {_usd_m(facts['dv20'])}"

    s_big = _step("Büyük ve likit şirket (en az 1 milyar $, fiyat en az 10 $)", bool(ok_g) if cap else None, liq)
    s_small = _step("Küçük ama likit şirket (300 milyon – 1 milyar $)", bool(ok_s) if cap else None, liq)
    s_any = _step("Yeterince büyük ve likit şirket (en az 300 milyon $)", bool(ok_g or ok_s) if cap else None, liq)
    sig = SmallCapSignals()
    past_vce = None if vce else _last_signal(live, lambda d: sig.check_vce_breakout(d)[0])
    past_thr = None if thr else _last_signal(live, lambda d: rules.check_thrust(d) and not sig.check_vce_breakout(d)[0])
    gone = " · son 10 seansta sinyal: {} (alış günü geçti)"
    s_vce = _step("Bugün sıkışma sonrası hacimli kırılım", vce,
                  _breakout_detail(vce, why, m, close) + (gone.format(past_vce) if past_vce else ""))
    s_thr = _step("Bugün hacimli sıçrama (tek günde en az %10)", thr,
                  ("aynı gün kırılım kuralı tetiklendi; sıçrama sayılmaz" if vce else _thrust_detail(live))
                  + (gone.format(past_thr) if past_thr else ""))
    s_grow = _growth_step(growth)
    s_spy, s_iwm = _regime_step(spy, "SPY"), _regime_step(iwm, "IWM")
    stop = f"Alınırsa stop: bugünün en düşüğü ${low:.2f} (alışın en çok %8 altı)."

    out: Dict[str, Dict] = {}

    def add(code: str, steps: List[Dict], note: str = "", verdict: Optional[str] = None):
        out[code] = dict(code=code, verdict=verdict or _verdict(steps), steps=steps, note=note)

    add("GRW", [s_big, s_vce, s_grow, s_spy], stop)
    add("GRWA", [s_big, s_vce, s_grow], stop)
    add("THR", [s_any, s_thr, s_grow, s_spy], stop)
    add("SML", [s_small, s_vce, s_grow, s_spy], stop)

    # Geri çekilme dönüşü (Ek AH PBK): aynı büyüme ve piyasa şartı; tetik 13 aylık barla ölçülür
    pb = rules.pullback_facts(bars)
    pbk = (not vce) and (not thr) and bool(pb["ok"])

    def _pbk_on(d):
        tail = d.tail(LIVE_BARS).reset_index(drop=True)
        return rules.check_pullback(d) and not sig.check_vce_breakout(tail)[0] and not rules.check_thrust(tail)
    past_pbk = None if pbk else _last_signal(bars, _pbk_on)
    s_pbk = _step("Bugün yükselen eğilimde geri çekilme dönüşü", None if pb.get("short_history") else pbk,
                  _pullback_detail(pb, vce, thr) + (gone.format(past_pbk) if past_pbk else ""))
    add("PBK", [s_any, s_pbk, s_grow, s_spy], stop)

    # Sade kırılım ailesi: eski kuralların sert filtreleri + aynı kırılım
    if old_filters is None:
        s_old = _step("Eski kuralların şirket filtreleri", None, "hesaplanamadı")
    else:
        s_old = _step("Eski kuralların şirket filtreleri", bool(old_filters.get("ok")),
                      "geçti" if old_filters.get("ok") else _FILTER_TR.get(str(old_filters.get("failed")),
                                                                         str(old_filters.get("failed") or "geçemedi")))
    add("H6", [s_old, s_vce], "Alınırsa 8. seansın kapanışında satılır; stop yok.")
    add("H6S", [s_old, s_vce, s_iwm], "Alınırsa stop alışın 2.5 günlük hareket altı; 8. seans kapanışında satılır.")
    add("H6SR", [s_old, s_vce, s_iwm], "Frenli kırılımla aynı alış; 8. seansta kârdaysa satılmaz, izlenir.")

    # Hizalı çerçeve: bilanço sürprizi ve lider rotasyonu seans indeksiyle çalışır
    frame = _frame({ticker: bars}, ticker, asof - timedelta(days=HISTORY_DAYS), asof)
    idx = list(frame.index.date) if frame is not None else []

    # H5 bilanço sürprizi
    if earnings is None:
        add("H5", [_step("Son bilanço", None, "bilanço takvimi şu an alınamadı")])
    else:
        best = None
        for x in earnings:
            if x.get("rep") is None or not x.get("ts"):
                continue
            r_day = rules.h5_reaction_session(x["ts"])
            if r_day <= asof and (best is None or r_day > best[0]):
                best = (r_day, x)
        if best is None:
            add("H5", [_step("Son bilanço", False, "açıklanmış bilanço bulunamadı")])
        else:
            r_day, x = best
            sur = x.get("surprise")
            steps = [_step("Kâr beklentiyi en az %10 aştı", rules.h5_qualifies(sur, x.get("est"), x.get("rep")),
                           f"{r_day.isoformat()} tepki günü: beklenti {x.get('est')}, açıklanan {x.get('rep')}"
                           + (f", sürpriz %{sur:+.0f}" if sur is not None else ""))]
            if r_day in idx and idx.index(r_day) > 0:
                i = idx.index(r_day)
                cl = frame["Close"]
                up = bool(cl.iloc[i] > cl.iloc[i - 1])
                steps.append(_step("Açıklamadan sonraki ilk gün yükselişle kapandı", up,
                                   f"${float(cl.iloc[i - 1]):.2f} → ${float(cl.iloc[i]):.2f}"))
                in_pool, _f = rules.pool_member(frame, i, shares)
                steps.append(_step("Şirket boyutu ve hacmi kurala uygun (300 milyon – 10 milyar $)", bool(in_pool) if shares else None, liq))
            else:
                steps.append(_step("Açıklamadan sonraki ilk gün yükselişle kapandı", None, "o günün fiyatı yok"))
            v = _verdict(steps)
            if v == "BUY" and r_day != asof:
                add("H5", steps, f"Sinyal {r_day.isoformat()} günü oluştu; kural ertesi açılışta aldı, alış günü geçti. "
                                 "20 seans tutulur.", verdict="PAST")
            else:
                add("H5", steps, "Alınırsa stop alışın 2.5 günlük hareket altı; en çok 20 seans tutulur.", verdict=v)

    # H4 içeriden alım: defterdeki kayıt
    h4 = sorted((r for r in ledger_rows if r.get("strategy") == "H4"), key=lambda r: str(r.get("signal_date") or ""))
    if not h4:
        add("H4", [_step("Son 30 günde en az 2 yönetici toplam 100.000 $ hisse aldı", None,
                         "gölge defterinde bu hisse için kayıt yok (bildirimler her gece taranır; tek hisse anlık sorgulanmaz)")],
            verdict="INFO")
    else:
        r = h4[-1]
        st = r.get("status")
        val = f"{r.get('signal_date')} bildirimi" + (f", toplam ${float(r['key']) / 1000:.0f}K alım" if r.get("key") else "")
        if st == "PENDING":
            add("H4", [_step("Yönetici alım kümesi", True, val)], "Kural sıradaki açılışta alır.", verdict="BUY")
        elif st == "SKIPPED":
            add("H4", [_step("Yönetici alım kümesi", True, val), _step("Kural aldı mı", False, str(r.get("reason") or "alınmadı"))])
        else:
            add("H4", [_step("Yönetici alım kümesi", True, val)],
                f"Kural {r.get('entry_date') or '?'} açılışında aldı ({'elde' if st == 'OPEN' else 'satıldı'}); alış günü geçti.",
                verdict="PAST")

    # MOM lider rotasyonu: yalnız adaylık
    if frame is None or asof not in idx:
        add("MOM", [_step("Dev şirket (en az 10 milyar $)", None, "fiyat geçmişi yetersiz")], verdict="UNKNOWN")
    else:
        f = rules.mom_facts(frame, idx.index(asof), cap)
        score = f["score"]
        steps = [_step("Dev ve likit şirket (en az 10 milyar $)", bool(f["in_pool"]) if cap else None, liq),
                 _step("200 günlük ortalamasının üstünde", bool(f["above"]),
                       f"kapanış ${f['close']:.2f}, ortalama ${f['sma200']:.2f}" if np.isfinite(f["sma200"]) else "ortalama hesaplanamadı"),
                 _step("12 aylık getirisi hesaplanabiliyor", bool(np.isfinite(score)),
                       f"son 12 ay (son ay hariç) %{100 * score:+.0f}" if np.isfinite(score) else "bir yıllık fiyat geçmişi yok")]
        v = _verdict(steps)
        add("MOM", steps, "Aday: ay sonunda ~860 dev şirket arasında ilk 10'a girerse ve piyasa yükselişteyse alınır. "
                          "Sırası tek hisseden hesaplanamaz." if v == "BUY" else "", verdict="INFO" if v == "BUY" else v)

    # Panik dibi (Ek AH DIP): dev şirket, yükselen eğilimde sert satış; piyasa ve büyüme şartı yok
    dp = rules.dip_facts(bars)
    ok_l, _fl = rules.grw_pool(bars, cap, rules.PARAMS_DIP)
    past_dip = None if dp["ok"] else _last_signal(bars, rules.check_dip)
    if dp.get("short_history"):
        steps = [_step("Dev ve likit şirket (en az 10 milyar $)", bool(ok_l) if cap else None, liq),
                 _step("200 günlük ortalamasının üstünde", None, "200 seanslık fiyat geçmişi yok")]
    else:
        steps = [_step("Dev ve likit şirket (en az 10 milyar $)", bool(ok_l) if cap else None, liq),
                 _step("200 günlük ortalamasının üstünde", dp["above_trend"],
                       f"kapanış ${dp['close']:.2f}, ortalama ${dp['sma200']:.2f}"),
                 _step("Son günlerde sert satıldı (2 günlük RSI 5'in altında)", dp["oversold"],
                       f"2 günlük RSI {dp['rsi2']:.1f}" + (gone.format(past_dip) if past_dip else "")),
                 _step("50 günlük ortalamanın en çok %5 altında", dp["near_mid"],
                       f"kapanış ${dp['close']:.2f}, 50 günlük ortalama ${dp['sma50']:.2f}")]
    add("DIP", steps, "Alınırsa stop: alışın %15 altı. Kapanış 5 günlük ortalamanın üstüne çıktığı gün satılır; "
                      "en geç 10. seansın kapanışında.")

    rows = [out[k] for k in ORDER]
    recent = sorted(ledger_rows, key=lambda r: (str(r.get("signal_date") or ""), r.get("id") or 0), reverse=True)[:8]
    return dict(
        ticker=ticker, asof=asof.isoformat(), bar_date=last_bar.isoformat(), close=close, cap=cap, ret_12m=ret_12m,
        past_signals=dict(breakout=past_vce, thrust=past_thr, pullback=past_pbk, dip=past_dip),
        spy=spy, iwm=iwm, rules=rows, buys=[r["code"] for r in rows if r["verdict"] == "BUY"],
        ledger=[{k: r.get(k) for k in ("strategy", "signal_date", "status", "reason", "entry_date", "entry_price",
                                       "exit_date", "net_pct")} for r in recent],
    )


def market_context(asof: date, src) -> Dict:
    """SPY ve IWM piyasa durumu (istek başına bir kez). Veri gecikmişse None."""
    from swing_trader.shadow.runner import _regime_on, _small_cap_regime

    def name(reg):
        return str(reg.get("regime", "UNKNOWN")).upper() if reg else None

    spy = iwm = None
    try:
        spy = name(_regime_on(src.fetch_bars({"SPY", "^VIX"}, asof - timedelta(days=400), asof), "SPY", asof))
    except Exception:
        logger.exception("Rule lookup: SPY regime failed")
    try:
        iwm = name(_small_cap_regime(src, asof))
    except Exception:
        logger.exception("Rule lookup: IWM regime failed")
    return dict(spy=spy, iwm=iwm)


def lookup(ticker: str, asof: date, ctx: Dict, src, old_filters: Optional[Dict], ledger_rows: List[Dict]) -> Dict:
    """Veriyi topla → ``evaluate``. Hisse verisi yoksa ya da son bar ``asof`` değilse ``error`` döner.

    ``old_filters``: eski kural analizinin sert filtre sonucu ({ok, failed}; ``api.routers.lookup`` zaten hesaplar)."""
    bars = (src.fetch_bars({ticker}, asof - timedelta(days=HISTORY_DAYS), asof) or {}).get(ticker)
    if bars is None or len(bars) < 60:
        return dict(ticker=ticker, asof=asof.isoformat(), error="Bu hisse için yeterli fiyat verisi alınamadı (sembol yanlış ya da çok yeni olabilir).")
    bars = bars.dropna(subset=["Close"]).sort_values("Date").reset_index(drop=True)
    last = pd.Timestamp(bars["Date"].iloc[-1]).date()
    if last != asof:
        return dict(ticker=ticker, asof=asof.isoformat(),
                    error=f"Son fiyat {last.isoformat()} gününe ait; beklenen seans {asof.isoformat()}. "
                          "Kurallar güncel olmayan fiyatla karar vermez; biraz sonra yeniden deneyin.")
    shares = src.shares_outstanding(ticker)
    try:
        growth = src.growth_check(ticker, asof)
    except Exception as e:                                # SEC'e ulaşılamadı → "veri yok" deme, "bilinmiyor" de
        logger.warning("Rule lookup: growth check failed for %s: %s", ticker, e)
        growth = None
    try:
        earnings = src.earnings_rows(ticker)
    except Exception as e:
        logger.warning("Rule lookup: earnings failed for %s: %s", ticker, e)
        earnings = None
    mine = [r for r in ledger_rows if str(r.get("ticker") or "").upper() == ticker]
    return evaluate(ticker, asof, bars, shares, growth, ctx.get("spy"), ctx.get("iwm"), earnings, old_filters, mine)
