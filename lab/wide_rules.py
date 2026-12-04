"""Ek AF tetikleri — SAF fonksiyonlar (veri kökü, ortam değişkeni ya da dosya okumaz; testler doğrudan çağırır).

Ön kayıt: lab/PREREGISTRATION.md Ek AF. Koşucu: lab/wide_af.py. Canlı karşılığı: swing_trader/shadow/rules.check_thrust.
"""
import pandas as pd

THR_GAIN, THR_RVOL = 0.10, 3.0
PBK_NEAR_HIGH, PBK_DROP, PBK_NEAR_SMA, PBK_SLOPE = 0.75, 0.92, 1.03, 10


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
