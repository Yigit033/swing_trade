"""Ek AG — THR tek başına hesap: büyüme şartı × piyasa şartı (dört sürüm), iki dönem.

Ön kayıt: lab/PREREGISTRATION.md Ek AG (T1–T3 koşulmadan yazıldı).

  python lab/thr_ag.py run      # → output/lab_liq/ag_result.json + seçim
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
from lab import wide_af as af  # noqa: E402
from lab.common import BENCH, LAB  # noqa: E402
from lab.wide_rules import thrust_mask  # noqa: E402


def prereg_sha256() -> str:
    s = (ROOT / "lab/PREREGISTRATION.md").read_bytes().decode("utf-8").replace("\r\n", "\n")
    sec = s[s.index("# Ek AG — "):]
    nxt = sec.find("\n# ", 1)
    if nxt != -1:
        sec = sec[:nxt]
    return hashlib.sha256((sec.rstrip("\n") + "\n").encode("utf-8")).hexdigest()


def cmd_run():
    import lab.h0_signals as h0
    from lab.common import actual_close, indicators, panels
    P = panels()
    C = P["Close"]
    cal = C.index
    I, ca = indicators(), actual_close()
    cap = I["cap"].reindex(columns=C.columns)
    base = (ca >= 10) & (I["avgvol63"] > 300_000)
    W = ((base & (I["dv20"] > 10e6) & (cap >= af.CAP_BIG))
         | (base & (I["dv20"] > 5e6) & (cap >= af.CAP_SMALL) & (cap < af.CAP_BIG)))
    W = W.reindex(columns=C.columns, fill_value=False).fillna(False)
    W[[x for x in BENCH if x in W.columns]] = False
    regimes = h0.regime_series()
    reg = pd.Series({d: v[0] for d, v in regimes.items()}).reindex(cal).fillna("UNKNOWN")
    bull = pd.DataFrame(np.repeat(reg.eq("BULL").values[:, None], C.shape[1], axis=1), index=cal, columns=C.columns)
    _, grow = pv.growth_panels(cal, C.columns)
    rs = pr.rs_score(P)
    thr = W & thrust_mask(P).fillna(False) & ~pr.vce_mask(P).fillna(False)
    V = dict(T0=thr & grow & bull, T1=thr & bull, T2=thr & grow, T3=thr)

    ref = json.loads((LAB / "af_result.json").read_text(encoding="utf-8"))["donemler"]
    res = dict(prereg_ek_ag_sha256=prereg_sha256(), donemler={})
    for per, (a, b) in pv.PERIODS.items():
        d = dict(aralik=[a, b], SPY=round(float(pv.buy_hold(P, "SPY", a, b)), 1))
        print(f"\n## {per} [{a} → {b}]  SPY {d['SPY']:+.1f}%")
        for k, m in V.items():
            p, _, Tk = af.portfolio(af.trades(P, {"THR": m}, rs, cap, a, b), C, fee=pv.FEE, cap0=pv.CAP0)
            if k == "T0":
                r = ref[per]["tek"]["THR"]
                assert (p["total_pct"], p["max_dd_pct"], p["taken"]) == (r["total_pct"], r["max_dd_pct"], r["taken"]), \
                    f"T0 yeniden üretilemedi: {p} vs {r}"
            top5 = Tk.net.sort_values().index[-5:]
            p["top5_haric_pct"] = af.portfolio(af.trades(P, {"THR": m}, rs, cap, a, b).drop(index=top5), C,
                                                fee=pv.FEE, cap0=pv.CAP0)[0]["total_pct"]
            d[k] = p
            print(f"   {k}: {p['total_pct']:+.1f}% düşüş {p['max_dd_pct']} işlem {p['taken']} kazanma %{p['win_pct']}"
                  f" ort. kazanç {p['avg_win_pct']} / kayıp {p['avg_loss_pct']} boş nakit %{p['idle_cash_pct']}"
                  f" | en iyi 5 hariç {p['top5_haric_pct']:+.1f}%")
        res["donemler"][per] = d
    A, B = res["donemler"]["A"], res["donemler"]["B"]
    better = [k for k in ("T1", "T2", "T3")
              if A[k]["total_pct"] > A["T0"]["total_pct"] and B[k]["total_pct"] > B["T0"]["total_pct"]]
    pick = max(better, key=lambda k: min(A[k]["total_pct"], B[k]["total_pct"])) if better else "T0"
    res["secim"] = dict(iki_donemde_T0dan_iyi=better, secilen=pick)
    print(f"\nİki dönemde de T0'dan çok kazandıran: {better or 'yok'} → seçilen: {pick}")
    (LAB / "ag_result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    {"run": cmd_run}[sys.argv[1]]()
