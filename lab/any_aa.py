"""Ek AA — ANY: GRW'yi piyasa şartı olmadan çalıştırmak, iki dönem.

Ön kayıt: lab/PREREGISTRATION.md Ek AA (karşılaştırma koşulmadan yazıldı).

  python lab/any_aa.py run      # → output/lab_liq/aa_result.json + hüküm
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

assert LAB.name == "lab_liq", f"Ek AA sürekli kökte koşar (output/lab_liq), etkin kök: {LAB}"
MAX_DD_SLACK = 3.0


def prereg_sha256() -> str:
    s = (ROOT / "lab/PREREGISTRATION.md").read_bytes().decode("utf-8").replace("\r\n", "\n")
    sec = s[s.index("# Ek AA — "):]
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
    _, grow = pv.growth_panels(cal, C.columns)
    bullm = pd.DataFrame(np.repeat(bull.values[:, None], C.shape[1], axis=1), index=cal, columns=C.columns)
    sig_any = pool & vce & grow
    sig_grw = sig_any & bullm                                              # GRW (Ek V "lidersiz")

    res = dict(prereg_ek_aa_sha256=prereg_sha256(), maliyet=dict(bps=pv.COST * 100, emir_ucreti=pv.FEE, hesap=pv.CAP0),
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
        Tk1 = Tk1.assign(rejim=[reg.at[pd.Timestamp(d)] for d in Tk1.signal_date], net=Tk1.ret_pct - pv.COST)
        extra = Tk1[Tk1.rejim != "BULL"]
        pooled_extra += list(extra.net)
        by = {k: dict(n=int(len(g)), ort_net=round(float(g.net.mean()), 3),
                      kazanma=round(100 * float((g.net > 0).mean()), 1)) for k, g in Tk1.groupby("rejim")}
        res["donemler"][per] = dict(
            aralik=[a, b], spy=round(pv.buy_hold(P, "SPY", a, b), 1), iwm=round(pv.buy_hold(P, "IWM", a, b), 1),
            GRW=p0, ANY=p1, sinyal_GRW=len(T0), sinyal_ANY=len(T1), rejime_gore=by,
            yillik=dict(GRW=_yearly(e0), ANY=_yearly(e1)),
            bull_disi_alinan=int(len(extra)),
            bull_disi_ort_net=round(float(extra.net.mean()), 3) if len(extra) else None,
            duyarlilik={"bps10": pr.portfolio_risk(T1, C, cost=0.10, fee=pv.FEE, cap0=pv.CAP0)[0],
                        "bps50": pr.portfolio_risk(T1, C, cost=0.50, fee=pv.FEE, cap0=pv.CAP0)[0]})
        d = res["donemler"][per]
        print(f"\n## {per} [{a} → {b}] SPY {d['spy']} IWM {d['iwm']}")
        print(f"   GRW {p0['total_pct']:+.1f}% (düşüş {p0['max_dd_pct']}) alınan {p0['taken']}"
              f" | ANY {p1['total_pct']:+.1f}% (düşüş {p1['max_dd_pct']}) alınan {p1['taken']}")
        print(f"   rejime göre (ANY alınan): {by}")
        print(f"   yıllık: {d['yillik']}")
    A, B = res["donemler"]["A"], res["donemler"]["B"]
    aa1 = all(x["ANY"]["total_pct"] > x["GRW"]["total_pct"] for x in (A, B))
    aa2 = all(x["ANY"]["max_dd_pct"] >= x["GRW"]["max_dd_pct"] - MAX_DD_SLACK for x in (A, B))
    me = float(np.mean(pooled_extra)) if pooled_extra else float("nan")
    aa3 = bool(pooled_extra) and me > 0
    verdict = "GEÇTİ" if (aa1 and aa2 and aa3) else "KALDI"
    res["birlesik"] = dict(bull_disi_n=len(pooled_extra), bull_disi_ort_net=round(me, 3),
                           AA1=aa1, AA2=aa2, AA3=aa3, hukum=verdict)
    print(f"\nAA1 {aa1} | AA2 {aa2} | AA3 {aa3} (BULL dışı n={len(pooled_extra)}, ort. net {me:.3f}) → {verdict}")
    (LAB / "aa_result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    {"run": cmd_run}[sys.argv[1]]()
