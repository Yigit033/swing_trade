"""Ek AB — NSQ: GRW'yi sıkışma şartı olmadan çalıştırmak, iki dönem.

Ön kayıt: lab/PREREGISTRATION.md Ek AB (karşılaştırma koşulmadan yazıldı).

  python lab/nsq_ab.py run      # → output/lab_liq/ab_result.json + hüküm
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

assert LAB.name == "lab_liq", f"Ek AB sürekli kökte koşar (output/lab_liq), etkin kök: {LAB}"
MAX_DD_SLACK = 3.0


def prereg_sha256() -> str:
    s = (ROOT / "lab/PREREGISTRATION.md").read_bytes().decode("utf-8").replace("\r\n", "\n")
    sec = s[s.index("# Ek AB — "):]
    nxt = sec.find("\n# ", 1)
    if nxt != -1:
        sec = sec[:nxt]
    return hashlib.sha256((sec.rstrip("\n") + "\n").encode("utf-8")).hexdigest()


def _yearly(e: pd.Series) -> dict:
    y = e.groupby(e.index.year).last()
    prev = np.r_[pv.CAP0, y.values[:-1]]
    return {int(k): round(float(v / p - 1) * 100, 1) for k, v, p in zip(y.index, y.values, prev)}


def cmd_run():
    import lab.h0_signals as h0
    from lab.common import actual_close, indicators, panels
    from lab.rotation import attach_pool
    P = panels()
    C = P["Close"]
    cal = C.index
    I, ca = indicators(), actual_close()
    pool = (ca >= 10) & (I["avgvol63"] > 300_000) & (I["dv20"] > 10e6) & (I["cap"] >= 1e9)
    pool = pool.reindex(columns=C.columns, fill_value=False).fillna(False)
    pool[[x for x in BENCH if x in pool.columns]] = False
    regimes = h0.regime_series()
    reg = pd.Series({d: v[0] for d, v in regimes.items()}).reindex(cal).fillna("UNKNOWN")
    bull = reg.eq("BULL")
    vce, rs = pr.vce_mask(P), pr.rs_score(P)
    O, H, Lw, V = P["Open"], P["High"], P["Low"], P["Volume"]
    pc = C.shift(1)
    tr = np.maximum(H - Lw, np.maximum((H - pc).abs(), (Lw - pc).abs())).where(pc.notna(), H - Lw)
    atr = tr.rolling(pr.VCE_ATR).mean() / C * 100
    far, near = pr.VCE_BASE
    base = atr.rolling(far - near).mean().shift(near + 1)
    sq = ((atr.shift(1) / base) < pr.VCE_SQUEEZE) & (base > 0)
    nsq = ((C > H.rolling(pr.VCE_LOOK).max().shift(1)) & (C > pc) & (C > C.rolling(50).mean())
           & (V / V.rolling(pr.VCE_RVOL_DAYS).mean() >= pr.VCE_RVOL))       # vce_mask − (squeeze & base>0)
    assert bool(((nsq & sq) == vce).all().all()), "nsq & squeeze, vce_mask ile birebir olmalı"
    _, grow = pv.growth_panels(cal, C.columns)
    bullm = pd.DataFrame(np.repeat(bull.values[:, None], C.shape[1], axis=1), index=cal, columns=C.columns)
    sig_grw = pool & vce & grow & bullm                                    # GRW (Ek V "lidersiz")
    sig_any = pool & nsq & grow & bullm                                    # NSQ

    res = dict(prereg_ek_ab_sha256=prereg_sha256(), maliyet=dict(bps=pv.COST * 100, emir_ucreti=pv.FEE, hesap=pv.CAP0),
               donemler={})
    ref = json.loads((LAB / "v_result.json").read_text(encoding="utf-8"))["betimleyici"]["lidersiz"]
    pooled_extra = []
    for per, (a, b) in pv.PERIODS.items():
        T0 = attach_pool(pr.pro_trades(P, sig_grw, rs, a, b), P, pool)
        T1 = attach_pool(pr.pro_trades(P, sig_any, rs, a, b), P, pool)
        p0, e0, _ = pr.portfolio_risk(T0, C, cost=pv.COST, fee=pv.FEE, cap0=pv.CAP0)
        p1, e1, Tk1 = pr.portfolio_risk(T1, C, cost=pv.COST, fee=pv.FEE, cap0=pv.CAP0)
        assert (p0["total_pct"], p0["max_dd_pct"]) == (ref[per]["portfoy"]["total_pct"],
                                                       ref[per]["portfoy"]["max_dd_pct"]), \
            f"GRW yeniden üretilemedi: {p0} vs {ref[per]['portfoy']}"
        Tk1 = Tk1.assign(rejim=["SIKISMA" if bool(sq.at[pd.Timestamp(d), t]) else "SIKISMASIZ"
                                for d, t in zip(Tk1.signal_date, Tk1.ticker)], net=Tk1.ret_pct - pv.COST)
        extra = Tk1[Tk1.rejim == "SIKISMASIZ"]
        pooled_extra += list(extra.net)
        by = {k: dict(n=int(len(g)), ort_net=round(float(g.net.mean()), 3),
                      kazanma=round(100 * float((g.net > 0).mean()), 1)) for k, g in Tk1.groupby("rejim")}
        res["donemler"][per] = dict(
            aralik=[a, b], spy=round(pv.buy_hold(P, "SPY", a, b), 1), iwm=round(pv.buy_hold(P, "IWM", a, b), 1),
            GRW=p0, NSQ=p1, sinyal_GRW=len(T0), sinyal_NSQ=len(T1), sikismaya_gore=by,
            yillik=dict(GRW=_yearly(e0), NSQ=_yearly(e1)),
            eklenen_alinan=int(len(extra)),
            eklenen_ort_net=round(float(extra.net.mean()), 3) if len(extra) else None,
            eklenen_medyan=round(float(extra.net.median()), 3) if len(extra) else None,
            eklenen_ilk5_haric_ort=round(float(extra.net.sort_values().iloc[:-5].mean()), 3) if len(extra) > 5 else None,
            duyarlilik={"bps10": pr.portfolio_risk(T1, C, cost=0.10, fee=pv.FEE, cap0=pv.CAP0)[0],
                        "bps50": pr.portfolio_risk(T1, C, cost=0.50, fee=pv.FEE, cap0=pv.CAP0)[0]})
        d = res["donemler"][per]
        print(f"\n## {per} [{a} → {b}] SPY {d['spy']} IWM {d['iwm']}")
        print(f"   GRW {p0['total_pct']:+.1f}% (düşüş {p0['max_dd_pct']}) alınan {p0['taken']}"
              f" | NSQ {p1['total_pct']:+.1f}% (düşüş {p1['max_dd_pct']}) alınan {p1['taken']}")
        print(f"   sıkışmaya göre (NSQ alınan): {by}")
        print(f"   yıllık: {d['yillik']}")
    A, B = res["donemler"]["A"], res["donemler"]["B"]
    ab1 = all(x["NSQ"]["total_pct"] > x["GRW"]["total_pct"] for x in (A, B))
    ab2 = all(x["NSQ"]["max_dd_pct"] >= x["GRW"]["max_dd_pct"] - MAX_DD_SLACK for x in (A, B))
    me = float(np.mean(pooled_extra)) if pooled_extra else float("nan")
    ab3 = bool(pooled_extra) and me > 0
    verdict = "GEÇTİ" if (ab1 and ab2 and ab3) else "KALDI"
    res["birlesik"] = dict(eklenen_n=len(pooled_extra), eklenen_ort_net=round(me, 3),
                           AB1=ab1, AB2=ab2, AB3=ab3, hukum=verdict)
    print(f"\nAB1 {ab1} | AB2 {ab2} | AB3 {ab3} (eklenen n={len(pooled_extra)}, ort. net {me:.3f}) → {verdict}")
    (LAB / "ab_result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    {"run": cmd_run}[sys.argv[1]]()
