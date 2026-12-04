"""Ek AF — Geniş av: SML (küçük büyüme kırılımı), THR (sıçrama), PBK (geri çekilme dönüşü), iki dönem.

Ön kayıt: lab/PREREGISTRATION.md Ek AF (karşılaştırma koşulmadan yazıldı).

  python lab/wide_af.py run      # → output/lab_liq/af_result.json + hüküm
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

assert LAB.name == "lab_liq", f"Ek AF sürekli kökte koşar (output/lab_liq), etkin kök: {LAB}"
MAX_DD_SLACK = 3.0
COST_BIG, COST_SMALL, CAP_BIG, CAP_SMALL = 0.20, 0.50, 1e9, 3e8
THR_GAIN, THR_RVOL = 0.10, 3.0
PBK_NEAR_HIGH, PBK_DROP, PBK_NEAR_SMA, PBK_SLOPE = 0.75, 0.92, 1.03, 10
KINDS = ("SML", "THR", "PBK")


def prereg_sha256() -> str:
    s = (ROOT / "lab/PREREGISTRATION.md").read_bytes().decode("utf-8").replace("\r\n", "\n")
    sec = s[s.index("# Ek AF — "):]
    nxt = sec.find("\n# ", 1)
    if nxt != -1:
        sec = sec[:nxt]
    return hashlib.sha256((sec.rstrip("\n") + "\n").encode("utf-8")).hexdigest()


def thrust_mask(P) -> pd.DataFrame:
    """THR tetiği: gün +%10, hacim ≥ 3 × 50 seans ort. (t dahil), kapanış günün üst yarısında, 20 seans zirvesi, SMA50 üstü."""
    H, L, C, V = (P[f] for f in ("High", "Low", "Close", "Volume"))
    return ((C / C.shift(1) - 1 >= THR_GAIN) & (V >= THR_RVOL * V.rolling(50).mean()) & (C >= (H + L) / 2)
            & (C > H.rolling(20).max().shift(1)) & (C > C.rolling(50).mean()))


def pullback_mask(P) -> pd.DataFrame:
    """PBK tetiği: yükselen eğilim + 50 günlük ortalamaya geri çekilme + dönüş günü."""
    H, L, C, V = (P[f] for f in ("High", "Low", "Close", "Volume"))
    s50, s200 = C.rolling(50).mean(), C.rolling(200).mean()
    low5 = L.rolling(5).min()
    return ((C > s200) & (s50 > s200) & (s50 > s50.shift(PBK_SLOPE)) & (C >= PBK_NEAR_HIGH * H.rolling(252).max())
            & (low5 <= PBK_DROP * H.rolling(20).max().shift(1)) & (low5 <= PBK_NEAR_SMA * s50)
            & (C > H.shift(1)) & (C > C.shift(1)) & (C > s50) & (V >= V.rolling(50).mean()))


def trades(P, masks: dict, key, cap, start, end) -> pd.DataFrame:
    """``masks``: tür → sinyal (ayrık). Birleşimde hisse başına tek açık pozisyon; her işleme tür ve maliyet yazılır."""
    union = None
    for m in masks.values():
        union = m if union is None else (union | m)
    T = pr.pro_trades(P, union, key, start, end)
    kind, cost = [], []
    for t in T.itertuples():
        kind.append(next(k for k, m in masks.items() if bool(m.at[t.signal_date, t.ticker])))
        c = cap.at[t.signal_date, t.ticker]
        cost.append(COST_BIG if np.isfinite(c) and c >= CAP_BIG else COST_SMALL)
    return T.assign(kind=kind, cost=cost)


def portfolio(T, C, fee, cap0):
    """pr.portfolio_risk ile aynı sıra ve formüller; tek fark işlem başına maliyet (``T.cost``)."""
    if len(T) == 0:
        return dict(total_pct=0.0, max_dd_pct=0.0, taken=0, idle_cash_pct=100.0), pd.Series(dtype=float), T.assign(net=[])
    T = T.sort_values(["entry_day", "key"], ascending=[True, False])
    days = C.index[(C.index >= T.entry_day.min()) & (C.index <= T.exit_day.max())]
    by_entry = {d: g for d, g in T.groupby("entry_day")}
    cash, pos, curve, closed, idle, taken, nets = cap0, [], [], [], [], [], {}

    def close_out(p):
        nonlocal cash
        cash += p["sh"] * p["exit_price"] * (1 - p["cost"] / 200) - fee
        closed.append(p["net"])

    for d in days:
        keep = []
        for p in pos:
            (close_out(p) if p["exit_day"] == d and p["at_open"] else keep.append(p))
        pos = keep
        eq_prev = cash + sum(p["sh"] * p["last"] for p in pos)
        for t in by_entry.get(d, pd.DataFrame()).itertuples():
            is_cold = len(closed) >= pr.COLD_STREAK and all(x < 0 for x in closed[-pr.COLD_STREAK:])
            alloc = min(pr.MAX_FRAC * eq_prev, (pr.RISK_COLD if is_cold else pr.RISK) * eq_prev / max(t.stop_dist, 1e-9))
            if alloc > cash or alloc <= 2 * fee:
                continue
            cash -= alloc
            taken.append(t.Index)
            net = t.ret_pct - t.cost - 200 * fee / alloc
            nets[t.Index] = net
            pos.append(dict(t=t.ticker, sh=(alloc - fee) / (t.entry_price * (1 + t.cost / 200)), exit_day=t.exit_day,
                            exit_price=t.exit_price, at_open=t.at_open, last=t.entry_price, net=net, cost=t.cost))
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
    Tk = T.loc[taken].assign(net=[nets[i] for i in taken])
    out = dict(total_pct=round(float((eq.iloc[-1] / cap0 - 1) * 100), 1),
               max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1),
               taken=len(taken), idle_cash_pct=round(100 * float(np.mean(idle)), 1),
               win_pct=round(100 * float((Tk.net > 0).mean()), 1) if len(Tk) else None,
               avg_win_pct=round(float(Tk.net[Tk.net > 0].mean()), 2) if (Tk.net > 0).any() else None,
               avg_loss_pct=round(float(Tk.net[Tk.net <= 0].mean()), 2) if (Tk.net <= 0).any() else None,
               mean_bars=round(float(Tk.bars.mean()), 1) if len(Tk) else None)
    return out, eq, Tk


def cmd_run():
    import lab.h0_signals as h0
    from lab.common import actual_close, indicators, panels
    P = panels()
    C = P["Close"]
    cal = C.index
    I, ca = indicators(), actual_close()
    cap = I["cap"].reindex(columns=C.columns)
    base = (ca >= 10) & (I["avgvol63"] > 300_000)
    G = (base & (I["dv20"] > 10e6) & (cap >= CAP_BIG)).reindex(columns=C.columns, fill_value=False).fillna(False)
    S = (base & (I["dv20"] > 5e6) & (cap >= CAP_SMALL) & (cap < CAP_BIG)).reindex(columns=C.columns,
                                                                                 fill_value=False).fillna(False)
    for pool in (G, S):
        pool[[x for x in BENCH if x in pool.columns]] = False
    regimes = h0.regime_series()
    reg = pd.Series({d: v[0] for d, v in regimes.items()}).reindex(cal).fillna("UNKNOWN")
    bullm = pd.DataFrame(np.repeat(reg.eq("BULL").values[:, None], C.shape[1], axis=1), index=cal, columns=C.columns)
    _, grow = pv.growth_panels(cal, C.columns)
    ok = grow & bullm
    vce, rs = pr.vce_mask(P).fillna(False), pr.rs_score(P)
    thr = thrust_mask(P).fillna(False) & ~vce
    pbk = pullback_mask(P).fillna(False) & ~vce & ~thr
    M = dict(GRW=G & vce & ok, SML=S & vce & ok, THR=(G | S) & thr & ok, PBK=(G | S) & pbk & ok)

    res = dict(prereg_ek_af_sha256=prereg_sha256(), donemler={})
    ref = json.loads((LAB / "v_result.json").read_text(encoding="utf-8"))["betimleyici"]["lidersiz"]
    kw = dict(fee=pv.FEE, cap0=pv.CAP0)
    for per, (a, b) in pv.PERIODS.items():
        p0, _, _ = portfolio(trades(P, dict(GRW=M["GRW"]), rs, cap, a, b), C, **kw)
        assert (p0["total_pct"], p0["max_dd_pct"]) == (ref[per]["portfoy"]["total_pct"],
                                                       ref[per]["portfoy"]["max_dd_pct"]), \
            f"GRW yeniden üretilemedi: {p0} vs {ref[per]['portfoy']}"
        d = dict(aralik=[a, b], SPY=round(float(pv.buy_hold(P, "SPY", a, b)), 1), GRW=p0, birlesim={}, tek={})
        print(f"\n## {per} [{a} → {b}]  SPY {d['SPY']:+.1f}%")
        print(f"   GRW: {p0['total_pct']:+.1f}% düşüş {p0['max_dd_pct']} işlem {p0['taken']} kazanma %{p0['win_pct']}")
        for k in KINDS:
            pu, _, Tu = portfolio(trades(P, dict(GRW=M["GRW"], **{k: M[k]}), rs, cap, a, b), C, **kw)
            pu["taken_kind"] = int((Tu.kind == k).sum())
            ps, _, _ = portfolio(trades(P, {k: M[k]}, rs, cap, a, b), C, **kw)
            d["birlesim"][k], d["tek"][k] = pu, ps
            print(f"   GRW+{k}: {pu['total_pct']:+.1f}% düşüş {pu['max_dd_pct']} işlem {pu['taken']} ({k} {pu['taken_kind']})"
                  f" | tek başına {k}: {ps['total_pct']:+.1f}% düşüş {ps['max_dd_pct']} işlem {ps['taken']}"
                  f" kazanma %{ps['win_pct']} ort. kazanç {ps['avg_win_pct']} / kayıp {ps['avg_loss_pct']}")
        pa, _, Ta = portfolio(trades(P, M, rs, cap, a, b), C, **kw)
        pa["by_kind"] = {k: int(v) for k, v in Ta.kind.value_counts().items()}
        d["hepsi"] = pa
        print(f"   hepsi tek hesapta: {pa['total_pct']:+.1f}% düşüş {pa['max_dd_pct']} işlem {pa['taken']} {pa['by_kind']}")
        res["donemler"][per] = d
    A, B = res["donemler"]["A"], res["donemler"]["B"]
    res["hukum"] = {}
    for k in KINDS:
        para = all(x["birlesim"][k]["total_pct"] > x["GRW"]["total_pct"] for x in (A, B))
        risk = all(x["birlesim"][k]["max_dd_pct"] >= x["GRW"]["max_dd_pct"] - MAX_DD_SLACK for x in (A, B))
        res["hukum"][k] = dict(para=para, risk=risk, hukum="GEÇTİ" if para and risk else "KALDI")
        print(f"GRW+{k}: para {para} | risk {risk} → {res['hukum'][k]['hukum']}")
    (LAB / "af_result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    {"run": cmd_run}[sys.argv[1]]()
