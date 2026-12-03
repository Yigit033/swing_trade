"""Ana kural (GRW) canlı sanal hesabı geçmiş testteki gibi mi davranıyor? — saf hesap, ekrandaki kart için.

Geçmiş test değerleri lab/PREREGISTRATION.md Ek AC raporundan (2016–2020 / 2021–2026, maliyet sonrası). Sınırlar
canlı veri görülmeden yazıldı (2026-12-03): kazanma %15–35, ortalama kazanan ≥ 3 × ortalama kaybeden (R), kapanmış
işlemlerden hesap düşüşü −%25'i geçmemeli (10 yılın en kötüsü −%23). Kıyas ancak ``MIN_TRADES`` kapanmış işlemden sonra.
Kuralı DEĞİŞTİRMEZ, işlem durdurmaz — yalnız gösterir.
"""
from typing import Dict, Iterable, List, Optional

from swing_trader.paper_trading.costs import net_of_cost

MIN_TRADES = 20
REFERENCE = dict(
    win_rate_pct=[17.2, 33.3], avg_win_pct=[18.7, 33.2], avg_loss_pct=[-5.3, -4.6],
    expectancy_r=[0.48, 0.68], avg_winner_r=[4.4, 7.9], avg_loser_r=[-1.2, -1.1],
    top5_excluded_return_pct=[-15.7, -5.1], max_dd_pct=[-22.8, -21.4], median_hold_sessions=[5, 12],
)
LIMITS = dict(win_rate_pct=[15.0, 35.0], winner_to_loser_r=3.0, max_dd_pct=-25.0)


def _mean(xs: List[float]) -> Optional[float]:
    return round(sum(xs) / len(xs), 3) if xs else None


def rule_check(closed: Iterable[Dict], cost_pct: float, fee_usd: float, start_equity: float) -> Dict:
    """``closed``: kapanmış GRW işlemleri (REJECTED hariç). Dönüş: canlı ölçüler + geçmiş test aralıkları + durum."""
    rows = []
    for t in sorted(closed, key=lambda t: str(t.get("exit_date") or "")):
        usd, pct = net_of_cost(t, cost_pct, fee_usd)
        if pct is None:
            continue
        e, s = float(t.get("entry_price") or 0), float(t.get("initial_stop") or t.get("stop_loss") or 0)
        dist = 100.0 * (e - s) / e if e > 0 and 0 < s < e else None
        rows.append(dict(usd=usd, pct=pct, r=None if not dist else pct / dist))
    n = len(rows)
    out: Dict = dict(closed=n, min_trades=MIN_TRADES, reference=REFERENCE, limits=LIMITS, flags=[])
    if n == 0:
        return dict(out, status="BEKLIYOR")
    wins, losses = [x for x in rows if x["pct"] > 0], [x for x in rows if x["pct"] <= 0]
    rs = [x["r"] for x in rows if x["r"] is not None]
    wr, lr = [x["r"] for x in wins if x["r"] is not None], [x["r"] for x in losses if x["r"] is not None]
    eq = peak = float(start_equity)
    dd = 0.0
    for x in rows:
        eq += x["usd"]
        peak = max(peak, eq)
        dd = min(dd, 100.0 * (eq / peak - 1))
    total = sum(x["usd"] for x in rows)
    top5 = sum(sorted((x["usd"] for x in rows), reverse=True)[:5])
    out.update(
        win_rate_pct=round(100.0 * len(wins) / n, 1), avg_win_pct=_mean([x["pct"] for x in wins]),
        avg_loss_pct=_mean([x["pct"] for x in losses]), expectancy_r=_mean(rs),
        avg_winner_r=_mean(wr), avg_loser_r=_mean(lr),
        net_total_usd=round(total, 2), net_total_pct=round(100.0 * total / start_equity, 2),
        top5_excluded_return_pct=round(100.0 * (total - top5) / start_equity, 2) if n > 5 else None,
        max_dd_pct=round(dd, 2))
    if dd <= LIMITS["max_dd_pct"]:
        out["flags"].append("MAX_DD")
    if n < MIN_TRADES:
        return dict(out, status="ALARM" if out["flags"] else "BEKLIYOR")
    lo, hi = LIMITS["win_rate_pct"]
    if not lo <= out["win_rate_pct"] <= hi:
        out["flags"].append("WIN_RATE")
    if out["avg_winner_r"] is None or out["avg_loser_r"] is None or \
            out["avg_winner_r"] < LIMITS["winner_to_loser_r"] * abs(out["avg_loser_r"]):
        out["flags"].append("WINNER_SIZE")
    return dict(out, status="ALARM" if out["flags"] else "UYUMLU")
