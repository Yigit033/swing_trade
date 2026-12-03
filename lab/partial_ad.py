"""Ek AD — PRT: GRW'de kısmi satış + başabaş + SMA20 izi, iki dönem.

Ön kayıt: lab/PREREGISTRATION.md Ek AD (karşılaştırma koşulmadan yazıldı).

  python lab/partial_ad.py run      # → output/lab_liq/ad_result.json + hüküm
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

assert LAB.name == "lab_liq", f"Ek AD sürekli kökte koşar (output/lab_liq), etkin kök: {LAB}"
MAX_DD_SLACK, PART_FRAC, PART_DAYS = 3.0, 1 / 3, (3, 5)


def prereg_sha256() -> str:
    s = (ROOT / "lab/PREREGISTRATION.md").read_bytes().decode("utf-8").replace("\r\n", "\n")
    sec = s[s.index("# Ek AD — "):]
    nxt = sec.find("\n# ", 1)
    if nxt != -1:
        sec = sec[:nxt]
    return hashlib.sha256((sec.rstrip("\n") + "\n").encode("utf-8")).hexdigest()


def walk(ie, O, L, C, S, stop, last, partial):
    """pr._walk_trail + isteğe bağlı kısmi satış. Dönüş: (xi, xp, neden, açılışta mı, kısmi (gün, fiyat) | None)."""
    entry, sell_next, pend, part = O[ie], False, False, None
    for k in range(ie, last + 1):
        if not np.isfinite(C[k]):
            continue
        if sell_next and np.isfinite(O[k]):
            return k, float(O[k]), "TRAIL", True, part
        if pend and np.isfinite(O[k]):
            part, pend, stop = (k, float(O[k])), False, max(stop, entry)       # 1/3 açılışta, kalan başabaş
        if L[k] <= stop:
            px = min(O[k], stop)
            return k, float(px), "STOP", bool(px == O[k] and k > ie), part
        if np.isfinite(S[k]) and C[k] < S[k]:
            sell_next = True
        n = k - ie + 1
        if partial and part is None and not pend and PART_DAYS[0] <= n <= PART_DAYS[1] and C[k] > entry:
            pend = True
    k = last
    while k > ie and not np.isfinite(C[k]):
        k -= 1
    return k, float(C[k]), "END", False, part


def trades(P, signal, key, start, end, sma=50, partial=False) -> pd.DataFrame:
    O, L, C = P["Open"], P["Low"], P["Close"]
    cal = C.index
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    per = cal[(cal >= start) & (cal <= end)]
    i0, last = cal.get_loc(per[0]) - 1, cal.get_loc(per[-1])
    sm = C.rolling(sma).mean()
    sig = signal.reindex(index=cal, columns=C.columns, fill_value=False).fillna(False).values[i0:last]
    rows = []
    for jc in np.where(sig.any(axis=0))[0]:
        t = C.columns[jc]
        o, lo, c, m = O[t].values, L[t].values, C[t].values, sm[t].values
        busy_until = -1
        for i in i0 + np.where(sig[:, jc])[0]:
            ie = i + 1
            if ie <= busy_until:
                continue
            px = o[ie]
            if not np.isfinite(px) or px <= 0 or not np.isfinite(lo[i]) or px <= lo[i]:
                continue
            stop = max(lo[i], (1 - pr.MAX_STOP) * px)
            xi, xp, why, at_open, part = walk(ie, o, lo, c, m, stop, last, partial)
            busy_until = xi
            rows.append(dict(strategy="PRO", ticker=t, signal_date=cal[i], entry_day=cal[ie], exit_day=cal[xi],
                             entry_price=float(px), exit_price=xp, ret_pct=100 * (xp / px - 1), reason=why,
                             key=float(key.iat[i, jc]) if np.isfinite(key.iat[i, jc]) else 0.0, at_open=at_open,
                             bars=xi - ie + 1, stop_dist=float((px - stop) / px),
                             part_day=cal[part[0]] if part else pd.NaT, part_price=part[1] if part else np.nan))
    T = pd.DataFrame(rows, columns=pr.COLS + ["part_day", "part_price"])
    return T.sort_values(["entry_day", "key"], ascending=[True, False]).reset_index(drop=True)


def portfolio(T, C, cost, fee, cap0):
    """pr.portfolio_risk ile aynı sıra ve formüller + kısmi satış (açılışta, girişlerden önce; ek emir ücreti)."""
    T = T.sort_values(["entry_day", "key"], ascending=[True, False])
    days = C.index[(C.index >= T.entry_day.min()) & (C.index <= T.exit_day.max())]
    by_entry = {d: g for d, g in T.groupby("entry_day")}
    cash, pos, curve, closed, idle, taken, allocs, nets = cap0, [], [], [], [], [], [], {}

    def close_out(p):
        nonlocal cash
        cash += p["sh"] * p["exit_price"] * (1 - cost / 200) - fee
        p["got"] += p["sh"] * p["exit_price"] * (1 - cost / 200) - fee
        net = 100 * (p["got"] / p["alloc"] - 1) if p["parted"] else p["net"]
        closed.append(net)
        nets[p["idx"]] = net

    for d in days:
        keep = []
        for p in pos:
            (close_out(p) if p["exit_day"] == d and p["at_open"] else keep.append(p))
        pos = keep
        for p in pos:                                                   # kısmi satış: açılışta
            if p["part_day"] == d and not p["parted"]:
                sold = p["sh"] * PART_FRAC
                got = sold * p["part_price"] * (1 - cost / 200) - fee
                cash += got
                p["got"] += got
                p["sh"] -= sold
                p["parted"] = True
        eq_prev = cash + sum(p["sh"] * p["last"] for p in pos)
        for t in by_entry.get(d, pd.DataFrame()).itertuples():
            is_cold = len(closed) >= pr.COLD_STREAK and all(x < 0 for x in closed[-pr.COLD_STREAK:])
            alloc = min(pr.MAX_FRAC * eq_prev, (pr.RISK_COLD if is_cold else pr.RISK) * eq_prev / max(t.stop_dist, 1e-9))
            if alloc > cash or alloc <= 2 * fee:
                continue
            cash -= alloc
            taken.append(t.Index)
            allocs.append(alloc / eq_prev)
            pos.append(dict(idx=t.Index, t=t.ticker, sh=(alloc - fee) / (t.entry_price * (1 + cost / 200)),
                            exit_day=t.exit_day, exit_price=t.exit_price, at_open=t.at_open, last=t.entry_price,
                            net=t.ret_pct - cost - 200 * fee / alloc, alloc=alloc, got=0.0, parted=False,
                            part_day=t.part_day, part_price=t.part_price))
        keep = []
        for p in pos:
            (close_out(p) if p["exit_day"] == d else keep.append(p))
        pos = keep
        for p in pos:
            v = C.at[d, p["t"]]
            if np.isfinite(v):
                p["last"] = v
        eq = cash + sum(p["sh"] * p["last"] for p in pos)
        curve.append(eq)
        idle.append(cash / eq)
    eq = pd.Series(curve, index=days)
    Tk = T.loc[taken].assign(net=[nets.get(i, np.nan) for i in taken])
    out = dict(total_pct=round(float((eq.iloc[-1] / cap0 - 1) * 100), 1),
               max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1),
               taken=len(taken), idle_cash_pct=round(100 * float(np.mean(idle)), 1),
               mean_bars=round(float(Tk.bars.mean()), 1), mean_position_pct=round(100 * float(np.mean(allocs)), 1))
    return out, eq, Tk


def cmd_run():
    import lab.h0_signals as h0
    from lab.common import actual_close, indicators, panels
    P = panels()
    C = P["Close"]
    cal = C.index
    I, ca = indicators(), actual_close()
    pool = (ca >= 10) & (I["avgvol63"] > 300_000) & (I["dv20"] > 10e6) & (I["cap"] >= 1e9)
    pool = pool.reindex(columns=C.columns, fill_value=False).fillna(False)
    pool[[x for x in BENCH if x in pool.columns]] = False
    regimes = h0.regime_series()
    reg = pd.Series({d: v[0] for d, v in regimes.items()}).reindex(cal).fillna("UNKNOWN")
    vce, rs = pr.vce_mask(P), pr.rs_score(P)
    _, grow = pv.growth_panels(cal, C.columns)
    bullm = pd.DataFrame(np.repeat(reg.eq("BULL").values[:, None], C.shape[1], axis=1), index=cal, columns=C.columns)
    sig = pool & vce & grow & bullm

    res = dict(prereg_ek_ad_sha256=prereg_sha256(), donemler={})
    ref = json.loads((LAB / "v_result.json").read_text(encoding="utf-8"))["betimleyici"]["lidersiz"]
    kw = dict(cost=pv.COST, fee=pv.FEE, cap0=pv.CAP0)
    for per, (a, b) in pv.PERIODS.items():
        p0, _, _ = portfolio(trades(P, sig, rs, a, b), C, **kw)                       # GRW: SMA50, kısmi yok
        assert (p0["total_pct"], p0["max_dd_pct"]) == (ref[per]["portfoy"]["total_pct"],
                                                       ref[per]["portfoy"]["max_dd_pct"]), \
            f"GRW yeniden üretilemedi: {p0} vs {ref[per]['portfoy']}"
        T1 = trades(P, sig, rs, a, b, sma=20, partial=True)
        p1, _, Tk = portfolio(T1, C, **kw)
        top5 = Tk.net.sort_values().index[-5:]
        d = dict(aralik=[a, b], GRW=p0, PRT=p1,
                 rapor=dict(kismi_satis_pct=round(100 * float(Tk.part_day.notna().mean()), 1),
                            kazanma_pct=round(100 * float((Tk.net > 0).mean()), 1),
                            ort_kazanc_pct=round(float(Tk.net[Tk.net > 0].mean()), 2),
                            ort_kayip_pct=round(float(Tk.net[Tk.net <= 0].mean()), 2),
                            ilk5_haric_getiri_pct=portfolio(T1.drop(index=top5), C, **kw)[0]["total_pct"]))
        res["donemler"][per] = d
        print(f"\n## {per} [{a} → {b}]")
        for k in ("GRW", "PRT"):
            x = d[k]
            print(f"   {k}: {x['total_pct']:+.1f}% düşüş {x['max_dd_pct']} işlem {x['taken']} boş nakit %{x['idle_cash_pct']}"
                  f" ort. tutuş {x['mean_bars']}")
        print("   rapor:", json.dumps(d["rapor"], ensure_ascii=False))
    A, B = res["donemler"]["A"], res["donemler"]["B"]
    para = all(x["PRT"]["total_pct"] > x["GRW"]["total_pct"] for x in (A, B))
    risk = all(x["PRT"]["max_dd_pct"] >= x["GRW"]["max_dd_pct"] - MAX_DD_SLACK for x in (A, B))
    res["hukum"] = dict(para=para, risk=risk, hukum="GEÇTİ" if para and risk else "KALDI")
    print(f"\nPRT: para {para} | risk {risk} → {res['hukum']['hukum']}")
    (LAB / "ad_result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    {"run": cmd_run}[sys.argv[1]]()
