"""GRW (canlı ana kural) geçmiş geceleri yeniden oynatma — canlı kodun KENDİ fonksiyonlarıyla.

Her seans gecesi "o geceymiş gibi": yalnız o güne kadarki barlar → canlı ``check_vce_breakout`` + ``grw_pool``
→ canlı ``_regime_on`` (SPY rejimi) → canlı ``growth_check`` (SEC, sinyal gününden önce dosyalanmış değerler)
→ canlı boyutlama (``_auto_track_grw``: %1 risk / 2 zarardan sonra %0.5, en çok %25, nakit sınırı, aynı hisse
açıkken yeni giriş yok) → canlı ``grw_plan`` (ertesi açılış girişi, stop, kapanış SMA50 altı → ertesi açılış).
Maliyet: 20 bps gidiş-dönüş + 1.5 $/emir (canlı hesapla aynı).

Canlıdan TEK fark — evren: canlı her gece Finviz'den o günün listesini çeker; geçmiş Finviz listesi yok. Yerine lab
evreni (output/lab_liq, ~3.600 ABD hissesi) kullanılır ve piyasa değeri o günkü (paylar × kapanış) alınır. Lab
evreni 2026'da listede olanlardır (yanılgı: arada borsadan çıkanlar yok).

  python scripts/replay_grw.py --start 2026-06-02 --end 2026-12-02 --out output/replay_grw
"""
import argparse
import functools
import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path

os.environ.setdefault("LAB_DATA", "output/lab_liq")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yfinance as yf  # noqa: E402

from swing_trader.shadow import sources as src  # noqa: E402
from swing_trader.shadow.rules import PARAMS_GRW as P, grw_plan, grw_pool  # noqa: E402
from swing_trader.shadow.runner import _regime_on  # noqa: E402
from swing_trader.small_cap.signals import SmallCapSignals  # noqa: E402


def download(tickers, start, end, chunk=250):
    """auto_adjust=False → ham OHLC (canlı pozisyon takibi gibi) + Adj Close (canlı tarama düzeltilmiş barla bakar)."""
    out = {}
    for i in range(0, len(tickers), chunk):
        part = tickers[i:i + chunk]
        raw = yf.download(part, start=start, end=end, auto_adjust=False, group_by="column", threads=True,
                          progress=False)
        for f in ("Open", "High", "Low", "Close", "Adj Close", "Volume"):
            out.setdefault(f, []).append(raw[f] if isinstance(raw.columns, pd.MultiIndex) else raw[[f]].rename(columns={f: part[0]}))
        print(f"  indirildi {min(i + chunk, len(tickers))}/{len(tickers)}", flush=True)
    return {f: pd.concat(v, axis=1).sort_index() for f, v in out.items()}


def frame(F, t, upto=None, adjusted=False):
    df = pd.DataFrame({k: F[k][t] for k in ("Open", "High", "Low", "Close", "Volume")})
    if adjusted:
        r = (F["Adj Close"][t] / F["Close"][t]).astype(float)
        for k in ("Open", "High", "Low", "Close"):
            df[k] = df[k] * r
    df = df.dropna(subset=["Close"])
    if upto is not None:
        df = df[df.index <= upto]
    df.index.name = "Date"
    return df.assign(Date=df.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-06-02")
    ap.add_argument("--end", default="2026-12-02")
    ap.add_argument("--cap0", type=float, default=10_000.0)
    ap.add_argument("--out", default="output/replay_grw")
    a = ap.parse_args()
    d0, d1 = pd.Timestamp(a.start), pd.Timestamp(a.end)
    outdir = ROOT / a.out
    outdir.mkdir(parents=True, exist_ok=True)

    from lab.common import indicators
    capp = indicators()["cap"]
    recent = capp[capp.index >= d0 - pd.Timedelta(days=30)]
    tickers = sorted(t for t, v in recent.max().items() if np.isfinite(v) and v >= 8e8 and "^" not in t)
    print(f"evren: {len(tickers)} hisse (son 6 ayda piyasa değeri ≥ 0.8 mlr $ olmuş)", flush=True)

    cache = outdir / "bars.pkl"
    if cache.exists():
        F = pd.read_pickle(cache)
    else:
        F = download(tickers, (d0 - pd.Timedelta(days=430)).date().isoformat(),
                     (d1 + pd.Timedelta(days=1)).date().isoformat())
        pd.to_pickle(F, cache)
    C, H, Lo, O, V = F["Close"], F["High"], F["Low"], F["Open"], F["Volume"]
    cal = C.index[(C.index >= d0) & (C.index <= d1)]

    # Geniş ön eleme (vektörel, kaçırmamak için gevşek): yeşil + önceki 20 günün zirvesi üstü + fiyat ≥ 9.
    # Asıl karar aşağıda canlı check_vce_breakout + grw_pool ile verilir.
    # (yeşil = kapanış > önceki kapanış; ilk sürümde yanlışlıkla kapanış > açılış yazılmıştı → lab ile kıyasta 33 kırılım
    # ve 1 alım sinyali eksik çıktı, 2026-12-03 düzeltildi.)
    loose = (C > H.shift(1).rolling(20).max()) & (C > C.shift(1)) & (C >= 9)
    sig = SmallCapSignals()

    # Piyasa değeri o gün: lab paneli (2026-11-20'ye kadar), sonrası son pay sayısı × kapanış.
    capd = capp.reindex(columns=C.columns)
    last_cap_day = capd.index[-1]

    def cap_on(t, d):
        if d <= last_cap_day:
            v = capd[t].loc[:d].dropna()
            return float(v.iloc[-1]) if len(v) else None
        v = capd[t].dropna()
        if not len(v) or not np.isfinite(C[t].get(last_cap_day, np.nan)):
            return None
        return float(v.iloc[-1]) * float(C[t].loc[d]) / float(C[t].loc[last_cap_day])

    spyvix = src.fetch_bars({"SPY", "^VIX"}, (d0 - pd.Timedelta(days=420)).date(), d1.date())
    src.sec_growth_facts = functools.lru_cache(maxsize=None)(src.sec_growth_facts)   # her hisse için SEC bir kez

    hits_by_day, regime_by_day = {}, {}
    for d in cal:
        day = d.date()
        reg = _regime_on(spyvix, "SPY", day)
        regime_by_day[day] = str((reg or {}).get("regime", "UNKNOWN")).upper()
        row = loose.loc[d]
        hits = []
        for t in row[row.fillna(False)].index:
            fa = frame(F, t, upto=d, adjusted=True).iloc[-126:]                 # canlı: 6 aylık düzeltilmiş bar
            if len(fa) < 55 or fa.index[-1] != d or not sig.check_vce_breakout(fa)[0]:
                continue
            ok, facts = grw_pool(fa, cap_on(t, d))
            if not ok:
                continue
            c = frame(F, t, upto=d, adjusted=True)["Close"]
            key = float(c.iloc[-1] / c.iloc[-253] - 1) if len(c) > 252 and c.iloc[-253] > 0 else 0.0
            hits.append(dict(ticker=t, close=float(C[t].loc[d]), low=float(Lo[t].loc[d]), key=key))
        hits_by_day[day] = sorted(hits, key=lambda h: -h["key"])
        print(f"{day} {regime_by_day[day]:8s} kırılım {len(hits)}: {[h['ticker'] for h in hits]}", flush=True)

    # ── Sanal hesap: canlı _auto_track_grw ile aynı karar sırası ───────────────────────────────────────────
    cost, fee = float(P["cost_pct"]), float(P["fee_per_order"])
    trades, log = [], []

    def net_usd(t):
        return t["size"] * (t["exit_price"] - t["entry_price"]) - t["size"] * t["entry_price"] * cost / 100 - 2 * fee

    for d in cal:
        day = d.date()
        closed = [t for t in trades if t["status"] == "CLOSED" and t["exit_day"] <= day]
        active = [t for t in trades if t["status"] in ("OPEN", "CLOSED") and t["exit_day"] > day]
        account = a.cap0 + sum(net_usd(t) for t in closed)
        last2 = sorted(closed, key=lambda t: t["exit_day"])[-int(P["cold_streak"]):]
        cold = len(last2) == int(P["cold_streak"]) and all(t["ret_pct"] - cost < 0 for t in last2)
        risk = float(P["risk_cold"] if cold else P["risk"])
        held = sum(t["size"] * t["entry_price"] for t in active)
        for h in hits_by_day[day]:
            t_, price, low = h["ticker"], h["close"], h["low"]
            rec = dict(day=day.isoformat(), ticker=t_, close=round(price, 2), ret_12m_pct=round(100 * h["key"], 1),
                       regime=regime_by_day[day])
            if regime_by_day[day] != P["buy_regime"]:
                log.append(dict(rec, outcome="NOT_BULL"))
                continue
            if any(x["ticker"] == t_ for x in active):
                log.append(dict(rec, outcome="TICKER_BUSY"))
                continue
            g = None
            for _ in range(3):
                try:
                    g = src.growth_check(t_, day)
                    break
                except Exception as e:  # noqa: BLE001 — SEC geçici hata: tekrar dene
                    print(f"  SEC hata {t_}: {e}", flush=True)
            if g is None:
                log.append(dict(rec, outcome="SEC_ERROR"))
                continue
            rec["sales_growth_pct"] = g.get("sales_growth_pct")
            if not g.get("known") or not g.get("ok"):
                log.append(dict(rec, outcome="GROWTH_FAIL" if g.get("known") else "NO_GROWTH_DATA"))
                continue
            stop_dist = (price - max(low, (1 - P["max_stop"]) * price)) / price
            if stop_dist <= 0:
                log.append(dict(rec, outcome="NO_STOP_DISTANCE"))
                continue
            size = int(min(P["max_frac"] * account, risk * account / stop_dist) / price)
            if size < 1 or held + size * price > account:
                log.append(dict(rec, outcome="NO_CASH"))
                continue
            fr = frame(F, t_)                                             # ham barlar (canlı takip: auto_adjust=False)
            fr = fr[fr.index <= d1]
            plan = grw_plan(fr, day)
            held += size * price
            if plan.get("status") == "SKIPPED":
                trades.append(dict(ticker=t_, signal_day=day, status="REJECTED_GAP", size=size, entry_price=price))
                log.append(dict(rec, outcome="REJECTED_GAP_AT_OPEN"))
                continue
            if plan.get("status") == "PENDING":
                log.append(dict(rec, outcome="PENDING_ENTRY"))
                continue
            tr = dict(ticker=t_, signal_day=day, entry_day=plan["entry_day"], entry_price=plan["entry_price"],
                      stop=round(plan["stop"], 2), size=size, risk_pct=100 * risk, status=plan["status"],
                      exit_reason=plan["exit_reason"], exit_day=plan.get("exit_day") or plan["mark_day"],
                      exit_price=plan["mark_price"], ret_pct=plan["ret_pct"], bars=plan["bars"],
                      sales_growth_pct=g.get("sales_growth_pct"), ret_12m_pct=round(100 * h["key"], 1))
            if tr["status"] == "OPEN":
                tr["exit_day"] = date(9999, 1, 1)                          # açık: kapanmış sayılmasın
                tr["mark_day"] = plan["mark_day"]
            trades.append(tr)
            log.append(dict(rec, outcome="ADDED", size=size))

    real = [t for t in trades if t["status"] in ("OPEN", "CLOSED")]
    for t in real:
        t["net_usd"] = round(net_usd(t), 2)
        t["net_pct"] = round(t["ret_pct"] - cost - 100 * 2 * fee / (t["size"] * t["entry_price"]), 2)
    closed = [t for t in real if t["status"] == "CLOSED"]
    opened = [t for t in real if t["status"] == "OPEN"]
    spy = spyvix["SPY"].set_index("Date")["Close"]
    spy.index = pd.to_datetime(spy.index)
    spy_ret = 100 * (float(spy[spy.index <= d1].iloc[-1]) / float(spy[spy.index >= d0].iloc[0]) - 1)
    summ = dict(
        donem=[a.start, a.end], baslangic_usd=a.cap0, gece=len(cal),
        rejim_gun={k: int(v) for k, v in pd.Series(regime_by_day).value_counts().items()},
        kirilim_toplam=sum(len(v) for v in hits_by_day.values()),
        alinan=len(real), kapanan=len(closed), acik=len(opened),
        kazanan=sum(t["net_usd"] > 0 for t in closed), kaybeden=sum(t["net_usd"] <= 0 for t in closed),
        realize_net_usd=round(sum(t["net_usd"] for t in closed), 2),
        acik_net_usd=round(sum(t["net_usd"] for t in opened), 2),
        toplam_net_usd=round(sum(t["net_usd"] for t in real), 2),
        toplam_net_pct=round(100 * sum(t["net_usd"] for t in real) / a.cap0, 2),
        spy_al_tut_pct=round(spy_ret, 2),
        sonuc_sayilari={k: int(v) for k, v in pd.Series([x["outcome"] for x in log]).value_counts().items()},
    )
    js = lambda o: o.isoformat() if isinstance(o, date) else str(o)  # noqa: E731
    (outdir / "replay_result.json").write_text(json.dumps(dict(ozet=summ, islemler=real, karar_kaydi=log),
                                                          ensure_ascii=False, indent=1, default=js), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    for t in real:
        print(f"{t['signal_day']} {t['ticker']:6s} giriş {t['entry_day']} ${t['entry_price']:.2f} x{t['size']} "
              f"→ {t['exit_reason']:5s} {t.get('mark_day') or t['exit_day']} ${t['exit_price']:.2f} "
              f"net {t['net_pct']:+.1f}% ({t['net_usd']:+.0f}$)")


if __name__ == "__main__":
    main()
