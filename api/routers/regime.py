"""
Market Regime API — current regime + history.
"""

import logging
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends
from api.auth import require_user
from api.deps import get_regime_storage, get_config

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/regime", tags=["regime"])


def entry_status(strategy: str, market_regime: Optional[str], loop_policy) -> dict:
    """Otomatik alım şu an açık mı? Canlı auto-scan ile AYNI kurallar (saf fonksiyon).

    GRW (ana kural): yalnız SPY rejimi BULL iken alım (``api.auto_scan._auto_track_grw``); BEAR, CAUTION ya da
    UNKNOWN → BLOCKED. Eski kurallar: tarama (SPY) rejimi + ``auto_entry_capacity``.
    status: BLOCKED | LIMITED | OPEN.
    """
    from swing_trader.shadow.rules import PARAMS_GRW
    from swing_trader.small_cap.thresholds import auto_entry_capacity

    strategy = str(strategy or "LEGACY").upper()
    regime = str(market_regime or "UNKNOWN").upper()
    if strategy == "GRW":
        ok = regime == PARAMS_GRW["buy_regime"]
        return dict(strategy="GRW", index="SPY", regime=regime, status="OPEN" if ok else "BLOCKED")
    out = dict(strategy="LEGACY", index="SPY", regime=regime, status="OPEN")
    cap = auto_entry_capacity(regime, loop_policy, 0)
    if cap == 0 and regime == "BEAR":
        out["status"] = "BLOCKED"
    elif cap is not None:
        out.update(status="LIMITED", max_open=int(loop_policy.caution_max_concurrent))
    return out


_SCAN_FIELDS = ("asof", "finished_at", "candidates", "fetched", "current_bar", "vce", "in_pool", "hits", "regime",
                "deferred", "error", "tickers", "wide", "small_candidates", "late_universe", "detail_n")

# Tarama ayrıntısı ekranında satır sırası: bulunanlar önce, veri eksikleri sonda.
_STEP_ORDER = ("HIT", "THR", "SML", "NOT_IN_POOL", "NO_SIGNAL", "STALE", "NO_BARS")


def scan_limits() -> dict:
    """Ekrandaki "şart şuydu" metinlerinin eşikleri — kilitli kurallardan okunur (ekrana elle yazılmaz)."""
    from swing_trader.shadow.rules import PARAMS_GRW as g, PARAMS_SML as s, PARAMS_THR as t
    from swing_trader.small_cap.signals import SmallCapSignals as sig

    return dict(squeeze=sig.VCE_SQUEEZE_RATIO, lookback=sig.VCE_BREAKOUT_LOOKBACK, rvol=sig.VCE_MIN_RVOL_GATE,
                price_min=g["price_min"], cap_min=g["cap_min"], dv20_min=g["dv20_min"], avgvol_min=g["avgvol63_min"],
                small_cap_min=s["cap_min"], small_dv20_min=s["dv20_min"], thr_gain=t["thr_gain"],
                thr_rvol=t["thr_rvol"], max_stop=g["max_stop"], sma=g["sma"], buy_regime=g["buy_regime"])


def scan_detail(scan: Optional[dict], rows: Optional[list]) -> dict:
    """Bir seansın tarama ayrıntısı (saf fonksiyon): aday satırları + sinyal verenlerin akıbeti + adım sayıları.

    ``rows`` = ``grw_scan_log.detail_for`` (None → o seansın ayrıntısı tutulmamış); ``scan`` = aynı seansın huni
    kaydı. Sinyal veren satırlara (HIT / THR / SML) akıbet, 12 aylık getiri, büyüme notu, adet ve stop eklenir.
    """
    scan = scan or {}
    main = {t.get("ticker"): t for t in scan.get("tickers") or []}
    wide = {w.get("ticker"): w for w in scan.get("wide") or []}
    out, counts = [], {}
    for r in rows or []:
        r = dict(r)
        step = r.get("step")
        counts[step] = counts.get(step, 0) + 1
        src = main.get(r.get("t")) if step == "HIT" else wide.get(r.get("t")) if step in ("THR", "SML") else None
        for k in ("outcome", "ret_12m", "growth", "shares", "est_stop", "low"):
            if src and src.get(k) is not None:
                r[k] = src[k]
        out.append(r)
    rank = {s: i for i, s in enumerate(_STEP_ORDER)}
    out.sort(key=lambda r: (rank.get(r.get("step"), 99), str(r.get("why") or ""), str(r.get("t") or "")))
    return dict(asof=scan.get("asof"), has_detail=rows is not None, scan={k: scan[k] for k in _SCAN_FIELDS if k in scan},
                rows=out, counts=counts)


def _grw_scans(limit: int = 10) -> list:
    """Ana kuralın son seans taramaları (en yeni önce): huni sayıları + kırılım veren hisseler ve akıbetleri."""
    try:
        from api import grw_scan_log
        return [{k: r.get(k) for k in _SCAN_FIELDS if k in r} for r in grw_scan_log.recent(limit)]
    except Exception:
        logger.exception("GRW scan log unavailable")
        return []


def system_health(scans: list, shadow: Optional[dict], now: datetime) -> Optional[dict]:
    """Ana sayfadaki "otomatik işler çalışıyor mu" satırı (saf fonksiyon).

    İki iş: gece taraması (sanal hesaplar; ``grw_scan_log``) ve gölge koşusu (``shadow.runner.run_health``).
    state: OK (beklenen seans tamam) | PARTIAL (koştu ama eksik/ertelendi) | WAITING (henüz koşmadı, son an
    geçmedi) | MISSED (son an = bir sonraki açılış geçti, hâlâ yok → o seans kayıp). ``shadow`` yoksa None.
    """
    if not shadow or not shadow.get("expected_asof") or not shadow.get("next_deadline"):
        return None
    expected = shadow["expected_asof"]
    past = now >= datetime.fromisoformat(str(shadow["next_deadline"]).replace("Z", "+00:00"))
    late = "MISSED" if past else "WAITING"
    top = scans[0] if scans else {}
    if top.get("asof") == expected:
        scan_state = "PARTIAL" if (top.get("error") or top.get("deferred")) else "OK"
    else:
        scan_state = late
    if (shadow.get("overdue_sessions") or 0) > 0:
        shadow_state = "MISSED"
    elif shadow.get("last_asof") == expected:
        shadow_state = "OK" if shadow.get("complete") else "PARTIAL"
    else:
        shadow_state = late
    return dict(
        expected_asof=expected, next_deadline=shadow["next_deadline"],
        scan=dict(state=scan_state, last_asof=top.get("asof"), finished_at=top.get("finished_at"),
                  issue=top.get("error") or top.get("deferred")),
        shadow=dict(state=shadow_state, last_asof=shadow.get("last_asof"), finished_at=shadow.get("decided_at"),
                    overdue_sessions=shadow.get("overdue_sessions"), issues=list(shadow.get("issues") or [])),
    )


def _health(scans: list) -> Optional[dict]:
    """Canlı durum → ``system_health``. Hata rejim yanıtını bozmasın → None."""
    try:
        from swing_trader.shadow.ledger import ShadowLedger
        from swing_trader.shadow.runner import run_health

        return system_health(scans, run_health(ShadowLedger()), datetime.now(timezone.utc))
    except Exception:
        logger.exception("System health unavailable")
        return None


def _entries(market_regime: Optional[str]) -> Optional[dict]:
    """Ana sayfadaki "alım açık mı" satırı. Hata rejim yanıtını bozmasın → None."""
    try:
        from swing_trader.small_cap.settings_config import load_settings

        settings = load_settings()
        out = entry_status(settings.auto_scan.strategy, market_regime, settings.backtest_loop)
        out["auto_scan_enabled"] = bool(settings.auto_scan.enabled)
        if out["strategy"] == "GRW":
            out["scans"] = _grw_scans()
            out["health"] = _health(out["scans"])
        return out
    except Exception:
        logger.exception("Entry status unavailable")
        return None


@router.get("/current")
def get_current_regime():
    """
    Her istekte canlı SPY/VIX ile rejim hesaplanır (scanner ile aynı kaynak).

    Eski davranış: DB'deki son satır dönülüyordu; save_regime aynı rejimde insert
    atladığı için SPY/VIX haftalarca güncellenmiyordu — tarama logları ile header çelişiyordu.
    """
    storage = get_regime_storage()
    try:
        from swing_trader.small_cap.signals import SmallCapSignals

        result = SmallCapSignals(get_config()).detect_market_regime()
    except Exception as e:
        logger.error("Live regime detection failed: %s", e)
        latest = storage.get_latest()
        if latest:
            out = {
                "regime": latest["regime"],
                "confidence": latest["confidence"],
                "spy_price": latest.get("spy_price"),
                "ma50": latest.get("ma50"),
                "ma200": latest.get("ma200"),
                "vix": latest.get("vix"),
                "spy_5d_return": latest.get("spy_5d_return"),
                "detected_at": latest.get("detected_at"),
                "stale_fallback": True,
                "fallback_reason": str(e)[:500],
                "entries": _entries(latest["regime"]),
            }
            de = latest.get("detect_error")
            if de:
                out["detect_error"] = de
            return out
        return {
            "regime": "UNKNOWN",
            "confidence": "TENTATIVE",
            "detected_at": None,
            "detect_error": str(e)[:500],
        }

    storage.save_regime(result)

    sampled_at = datetime.now().replace(microsecond=0).isoformat()
    out = {
        "regime": result["regime"],
        "confidence": result["confidence"],
        "spy_price": result.get("spy_price"),
        "ma50": result.get("ma50"),
        "ma200": result.get("ma200"),
        "vix": result.get("vix"),
        "spy_5d_return": result.get("spy_5d_return"),
        "bull_days_5": result.get("bull_days_5"),
        "detected_at": sampled_at,
        "live": True,
        "entries": _entries(result["regime"]),
    }
    if result.get("detect_error"):
        out["detect_error"] = result["detect_error"]
    return out


@router.get("/scan-detail", dependencies=[Depends(require_user)])
def get_scan_detail(asof: Optional[str] = None):
    """Ana kural taramasının aday aday ayrıntısı: Finviz'den gelen her hisse hangi adımda kaldı. Salt okuma.

    ``asof`` verilmezse en yeni seans. ``sessions`` = seçilebilir seanslar (ayrıntısı olan / olmayan).
    """
    from api import grw_scan_log

    scans = grw_scan_log.recent(grw_scan_log.KEEP)
    scan = next((s for s in scans if s.get("asof") == asof), None) if asof else (scans[0] if scans else None)
    out = scan_detail(scan, grw_scan_log.detail_for(scan["asof"]) if scan else None)
    out["sessions"] = [dict(asof=s.get("asof"), finished_at=s.get("finished_at"), detail=bool(s.get("detail_n")))
                       for s in scans]
    out["limits"] = scan_limits()
    return out


@router.get("/history")
def get_regime_history(limit: int = 30):
    """Get regime change history."""
    storage = get_regime_storage()
    history = storage.get_history(limit=limit)
    return {"history": history, "count": len(history)}
