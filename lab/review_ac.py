"""Ek AC — dış inceleme önerileri: GRW'de üç tekil değişiklik + istenen raporlama, iki dönem.

Ön kayıt: lab/PREREGISTRATION.md Ek AC (karşılaştırmalar koşulmadan yazıldı).

  python lab/review_ac.py run      # → output/lab_liq/ac_result.json + hükümler
"""
import os

os.environ.setdefault("LAB_DATA", "output/lab_liq")
os.environ.setdefault("LAB_EVAL_START", "2016-01-04")
os.environ.setdefault("LAB_EVAL_END", "")

import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lab import pro_rules as pr  # noqa: E402
from lab import pro_v as pv  # noqa: E402
from lab.common import BENCH, LAB  # noqa: E402

assert LAB.name == "lab_liq", f"Ek AC sürekli kökte koşar (output/lab_liq), etkin kök: {LAB}"
MAX_DD_SLACK, CHASE = 3.0, 1.05


def prereg_sha256() -> str:
    s = (ROOT / "lab/PREREGISTRATION.md").read_bytes().decode("utf-8").replace("\r\n", "\n")
    sec = s[s.index("# Ek AC — "):]
    nxt = sec.find("\n# ", 1)
    if nxt != -1:
        sec = sec[:nxt]
    return hashlib.sha256((sec.rstrip("\n") + "\n").encode("utf-8")).hexdigest()


def trades(P, signal, key, start, end, atr=None, pivot=None, atr_floor=False, chase=None) -> pd.DataFrame:
    """pr.pro_trades ile aynı (trail çıkışı); iki isteğe bağlı fark: stop tabanı 1 ATR, kovalama sınırı.
    Ek sütunlar: atr_frac (ATR ÷ giriş), over_pivot (giriş ÷ kırılım seviyesi − 1)."""
    O, L, C = P["Open"], P["Low"], P["Close"]
    cal = C.index
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    per = cal[(cal >= start) & (cal <= end)]
    i0, last = cal.get_loc(per[0]) - 1, cal.get_loc(per[-1])
    s50 = C.rolling(50).mean()
    sig = signal.reindex(index=cal, columns=C.columns, fill_value=False).fillna(False).values[i0:last]
    rows = []
    for jc in np.where(sig.any(axis=0))[0]:
        t = C.columns[jc]
        o, lo, c, m50 = O[t].values, L[t].values, C[t].values, s50[t].values
        a, pvt = atr[t].values, pivot[t].values
        busy_until = -1
        for i in i0 + np.where(sig[:, jc])[0]:
            ie = i + 1
            if ie <= busy_until:
                continue
            px = o[ie]
            if not np.isfinite(px) or px <= 0 or not np.isfinite(lo[i]) or px <= lo[i]:
                continue
            over = px / pvt[i] - 1 if np.isfinite(pvt[i]) and pvt[i] > 0 else np.nan
            if chase is not None and np.isfinite(over) and px > chase * pvt[i]:
                continue                                               # AC3: kırılım seviyesinin %5 üstünden açılış
            stop = max(lo[i], (1 - pr.MAX_STOP) * px)
            if atr_floor and np.isfinite(a[i]) and a[i] > 0:           # AC2: uzaklık en az 1 ATR, en çok %8
                d = min(max(px - lo[i], a[i]), pr.MAX_STOP * px)
                stop = px - d
            xi, xp, why, at_open = pr._walk_trail(ie, o, lo, c, m50, stop, last)
            busy_until = xi
            rows.append(dict(strategy="PRO", ticker=t, signal_date=cal[i], entry_day=cal[ie], exit_day=cal[xi],
                             entry_price=float(px), exit_price=xp, ret_pct=100 * (xp / px - 1), reason=why,
                             key=float(key.iat[i, jc]) if np.isfinite(key.iat[i, jc]) else 0.0, at_open=at_open,
                             bars=xi - ie + 1, stop_dist=float((px - stop) / px),
                             atr_frac=float(a[i] / px) if np.isfinite(a[i]) else np.nan, over_pivot=float(over)))
    T = pd.DataFrame(rows, columns=pr.COLS + ["atr_frac", "over_pivot"])
    return T.sort_values(["entry_day", "key"], ascending=[True, False]).reset_index(drop=True)


def describe(Tk, p, C, T_all) -> dict:
    """İncelemenin istediği raporlama — GRW'nin ALDIĞI işlemler üzerinde."""
    net = Tk.ret_pct - pv.COST
    win, loss = net[net > 0], net[net <= 0]
    r = net / (100 * Tk.stop_dist)
    # fren: girişten önce kapanmış (aynı gün açılışta kapananlar dahil) son 2 işlem zararda mı
    cold = []
    for t in Tk.itertuples():
        prev = Tk[(Tk.exit_day < t.entry_day) | ((Tk.exit_day == t.entry_day) & Tk.at_open)].sort_values("exit_day")
        last2 = (prev.ret_pct - pv.COST).tail(pr.COLD_STREAK)
        cold.append(len(last2) == pr.COLD_STREAK and bool((last2 < 0).all()))
    cold = np.array(cold)
    tight = Tk.stop_dist < Tk.atr_frac
    top5 = Tk.ret_pct.sort_values().index[-5:]
    p_wo, _, _ = pr.portfolio_risk(T_all.drop(index=top5), C, cost=pv.COST, fee=pv.FEE, cap0=pv.CAP0)
    return dict(
        islem=int(len(Tk)), kazanma_pct=round(100 * float((net > 0).mean()), 1),
        ort_kazanc_pct=round(float(win.mean()), 2), ort_kayip_pct=round(float(loss.mean()), 2),
        medyan_net_pct=round(float(net.median()), 2), beklenti_R=round(float(r.mean()), 3),
        ort_kazanan_R=round(float(r[net > 0].mean()), 2), ort_kaybeden_R=round(float(r[net <= 0].mean()), 2),
        ilk5_haric_getiri_pct=p_wo["total_pct"], yatirimda_pct=round(100 - p["idle_cash_pct"], 1),
        fren_devrede_pct=round(100 * float(cold.mean()), 1),
        fren_devrede_kazananlarin_pct=round(100 * float(cold[(net > 0).values].mean()), 1),
        stop_1atr_alti_pct=round(100 * float(tight.mean()), 1),
        stop_olma_dar_pct=round(100 * float((Tk[tight].reason == "STOP").mean()), 1),
        stop_olma_genis_pct=round(100 * float((Tk[~tight].reason == "STOP").mean()), 1),
        net_dar_pct=round(float(net[tight].mean()), 2), net_genis_pct=round(float(net[~tight].mean()), 2),
        medyan_stop_uzakligi_pct=round(100 * float(Tk.stop_dist.median()), 2),
        kovalama_pct=round(100 * float((Tk.over_pivot > CHASE - 1).mean()), 1),
        net_kovalama_pct=round(float(net[Tk.over_pivot > CHASE - 1].mean()), 2),
        ort_pozisyon_pct=p["mean_position_pct"], medyan_tutus=float(Tk.bars.median()))


def cmd_run():
    import lab.h0_signals as h0
    from lab.common import actual_close, indicators, panels
    from lab.rotation import attach_pool
    P = panels()
    C, H, Lw = P["Close"], P["High"], P["Low"]
    cal = C.index
    I, ca = indicators(), actual_close()
    pool = (ca >= 10) & (I["avgvol63"] > 300_000) & (I["dv20"] > 10e6) & (I["cap"] >= 1e9)
    pool = pool.reindex(columns=C.columns, fill_value=False).fillna(False)
    pool[[x for x in BENCH if x in pool.columns]] = False
    regimes = h0.regime_series()
    reg = pd.Series({d: v[0] for d, v in regimes.items()}).reindex(cal).fillna("UNKNOWN")
    bull = reg.eq("BULL")
    vce, rs = pr.vce_mask(P), pr.rs_score(P)
    _, grow = pv.growth_panels(cal, C.columns)
    bullm = pd.DataFrame(np.repeat(bull.values[:, None], C.shape[1], axis=1), index=cal, columns=C.columns)
    sig = pool & vce & grow & bullm
    pc = C.shift(1)
    tr = np.maximum(H - Lw, np.maximum((H - pc).abs(), (Lw - pc).abs())).where(pc.notna(), H - Lw)
    atr = tr.rolling(pr.VCE_ATR).mean()
    pivot = H.rolling(pr.VCE_LOOK).max().shift(1)

    res = dict(prereg_ek_ac_sha256=prereg_sha256(), maliyet=dict(bps=pv.COST * 100, emir_ucreti=pv.FEE, hesap=pv.CAP0),
               donemler={})
    ref = json.loads((LAB / "v_result.json").read_text(encoding="utf-8"))["betimleyici"]["lidersiz"]
    kw = dict(cost=pv.COST, fee=pv.FEE, cap0=pv.CAP0)
    for per, (a, b) in pv.PERIODS.items():
        T0 = attach_pool(trades(P, sig, rs, a, b, atr, pivot), P, pool)
        p0, _, Tk0 = pr.portfolio_risk(T0, C, **kw)
        assert (p0["total_pct"], p0["max_dd_pct"]) == (ref[per]["portfoy"]["total_pct"],
                                                       ref[per]["portfoy"]["max_dd_pct"]), \
            f"GRW yeniden üretilemedi: {p0} vs {ref[per]['portfoy']}"
        T2 = attach_pool(trades(P, sig, rs, a, b, atr, pivot, atr_floor=True), P, pool)
        T3 = attach_pool(trades(P, sig, rs, a, b, atr, pivot, chase=CHASE), P, pool)
        v = dict(AC1=pr.portfolio_risk(T0, C, cold=pr.RISK, **kw)[0],
                 AC2=pr.portfolio_risk(T2, C, **kw)[0], AC3=pr.portfolio_risk(T3, C, **kw)[0])
        res["donemler"][per] = dict(aralik=[a, b], spy=round(pv.buy_hold(P, "SPY", a, b), 1), GRW=p0, **v,
                                    rapor=describe(Tk0, p0, C, T0))
        print(f"\n## {per} [{a} → {b}] SPY {res['donemler'][per]['spy']}")
        for k in ("GRW", "AC1", "AC2", "AC3"):
            x = res["donemler"][per][k]
            print(f"   {k}: {x['total_pct']:+.1f}% düşüş {x['max_dd_pct']} işlem {x['taken']} boş nakit %{x['idle_cash_pct']}"
                  f" ort. pozisyon %{x['mean_position_pct']}")
        print("   rapor:", json.dumps(res["donemler"][per]["rapor"], ensure_ascii=False))
    A, B = res["donemler"]["A"], res["donemler"]["B"]
    res["hukum"] = {}
    for k in ("AC1", "AC2", "AC3"):
        para = all(x[k]["total_pct"] > x["GRW"]["total_pct"] for x in (A, B))
        risk = all(x[k]["max_dd_pct"] >= x["GRW"]["max_dd_pct"] - MAX_DD_SLACK for x in (A, B))
        res["hukum"][k] = dict(para=para, risk=risk, hukum="GEÇTİ" if para and risk else "KALDI")
        print(f"{k}: para {para} | risk {risk} → {res['hukum'][k]['hukum']}")
    (LAB / "ac_result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    {"run": cmd_run}[sys.argv[1]]()
