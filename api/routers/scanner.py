"""
SmallCap Scanner router.
GET  /api/scanner/chart          - OHLCV + indicators for any ticker
POST /api/scanner/smallcap       - run SmallCap scan (sync, legacy)
POST /api/scanner/smallcap/start - queue background scan → { job_id }
GET  /api/scanner/smallcap/job/{job_id} - poll status + result when done
POST /api/scanner/track          - add a signal to paper trades via tracker (duplicate-safe)
"""

from __future__ import annotations

import logging
import threading
import datetime
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Callable, Optional

from api.deps import (
    get_smallcap_engine,
    get_paper_tracker,
    get_fetcher,
    get_regime_storage,
    get_signal_history_storage,
)
from api.auth import get_current_user_id
from api.utils import sanitize_for_json
from api.scanner_jobs import (
    create_exclusive_scan_job,
    get_job_public,
    run_scan_worker,
    current_scan_job_id,
)
from swing_trader.utils.market_calendar import last_completed_session, us_market_session

router = APIRouter()
logger = logging.getLogger(__name__)

# Fetch başarısı bu oranın altındaysa evren/veri kaynağı bozuk kabul edilir.
# 2026-07-17: Finviz HTML değişikliği tüm ticker'ların ilk harfini çiftledi
# (ARVN→AARVN) ve tarama sessizce 3/146 hisseyle koşup "0 sinyal" döndü.
# Bu eşik o sınıf arızayı sessiz geçmek yerine static-evren fallback'ine,
# o da tutmazsa açık bir data_quality hatasına çevirir.
MIN_FETCH_SUCCESS_RATIO = 0.5

# Hisselerin bu orandan fazlası beklenen son seansın GERİSİNDE kalmışsa tarama
# durdurulur. 2026-08-04: yfinance 03 Ağustos barını tüm piyasa için OHLC=NaN
# döndürdü (SPY ve AAPL dahil); NaN-guard barı düşürünce sistem sessizce iki
# seans eski veriyle koştu. Fetch-oranı devre kesicisi bunu yakalamıyor çünkü
# fetch başarılı — eksik olan yalnız en son bar. Sessizce bayat sinyal üretmek
# hiç üretmemekten kötü: geçmiş bir kırılımı "bugünün fırsatı" sanıp ölçülen
# t+1 girişini kaçırırız.
STALE_ABORT_RATIO = 0.5

SESSION_WARNINGS = {
    "pre_market": (
        "Tarama pre-market'te çalıştı (ET < 09:30): Finviz'in anlık Change/RelVol "
        "kolonları açılıştan önce sıfırlanır — RelVol tabanlı sorgular (birincil VCE "
        "breakout-day sorguları dahil) boş döner ve momentum sıralaması pre-market "
        "gürültüsüyle hesaplanır. En sağlıklı pencere: seans içi son saatler veya kapanış sonrası."
    ),
    "closed": (
        "Piyasa kapalı (hafta sonu/tatil): Finviz verileri son tamamlanan seansa ait — "
        "sonuçlar plan amaçlıdır, canlı momentum içermez."
    ),
    "regular": (
        "Seans içi tarama: günlük bar kuralları yalnız TAMAMLANMIŞ barda karar verebildiği "
        "için sinyaller DÜNÜN barına ait — ölçülen giriş (bugünün açılışı) çoktan geçti, bu "
        "adaylar takibe alınamaz. Kanonik tarama penceresi: kapanış sonrası (23:05+ TR saati)."
    ),
}


class TrackSignalRequest(BaseModel):
    ticker: str
    entry_price: float
    stop_loss: float
    target_1: float
    target_2: Optional[float] = None
    swing_type: str = "A"
    quality_score: float = 0
    position_size: int = 100
    hold_days_max: int = 7
    atr: Optional[float] = 0
    date: Optional[str] = None
    # Sunucu tarafı boyut hesabının tabanı. İstemci göndermezse motorun
    # varsayılan tarama portföyü (10k) kullanılır.
    portfolio_value: float = 10000


def _authoritative_position_size(body: "TrackSignalRequest") -> int:
    """
    Pozisyon boyutunu SUNUCUDA yeniden hesapla — istemciden gelene güvenme.

    2026-08-03 adli tıp: canlı hesapta üç işlem aşırı boyutluydu (NSP 2901 hisse
    = 141.830$ pozisyon / 11.546$ risk, izin verilen 150$'ın 77 katı; TH 6x,
    CPRX 10x — CPRX tam olarak portfolio_value=100.000$ ile eşleşiyor). Motor
    (risk.py calculate_position_size) doğru hesaplıyordu: hem %1.5 risk bütçesi
    hem tipe özgü portföy tavanı (C/A %25, B %20, S %15) uygulanıyor. Sızıntı bu
    endpoint'teydi: `position_size` istemciden ne gelirse doğrudan DB'ye
    yazılıyordu. Tek bir bozuk boyut, -1.92%'lik bir fiyat hareketini -2.727$
    zarara çevirdi ve hesabın toplam sonucunu (başabaş → -3.343$) tersine çevirdi.

    Risk-kritik bir sayı asla istemciden alınmaz. İstemcinin gönderdiği değer
    yalnızca üst sınır olarak kullanılır (kullanıcı daha küçük pozisyon isteyebilir).
    """
    from swing_trader.small_cap.risk import SmallCapRisk

    risk = SmallCapRisk()
    server_size, risk_amount = risk.calculate_position_size(
        portfolio_value=body.portfolio_value,
        entry_price=body.entry_price,
        stop_loss=body.stop_loss,
        swing_type=body.swing_type or "A",
    )
    if server_size <= 0:
        # entry <= stop gibi tutarsız girdi — motorun reddini aynen taşı.
        logger.warning(
            "%s: sunucu boyutu 0 (entry=%.4f stop=%.4f) — istemci boyutu (%d) yok sayıldı",
            body.ticker, body.entry_price, body.stop_loss, body.position_size,
        )
        return 0

    client_size = max(0, int(body.position_size or 0))
    final = min(client_size, server_size) if client_size > 0 else server_size

    if client_size > server_size:
        logger.warning(
            "%s: istemci boyutu %d, sunucu tavanı %d (risk %.0f$, portföy %.0f$) — tavana çekildi",
            body.ticker, client_size, server_size, risk_amount, body.portfolio_value,
        )
    return final


@router.post("/track")
def track_signal(
    body: TrackSignalRequest,
    user_id: Optional[str] = Depends(get_current_user_id),
):
    """
    Add a signal to paper trades using the tracker (duplicate-safe).
    Returns: {"status": "added", "trade_id": N} or {"status": "duplicate"}
    """
    tracker = get_paper_tracker()
    position_size = _authoritative_position_size(body)
    if position_size <= 0:
        return sanitize_for_json({
            "status": "invalid_risk",
            "trade_id": -4,
            "detail": "Giriş fiyatı stop'un üstünde değil — pozisyon boyutu hesaplanamadı.",
        })
    signal = {
        "ticker": body.ticker,
        "entry_price": body.entry_price,
        "stop_loss": body.stop_loss,
        "target_1": body.target_1,
        "target_2": body.target_2 or body.target_1,
        "swing_type": body.swing_type,
        "quality_score": body.quality_score,
        "position_size": position_size,
        "hold_days_max": body.hold_days_max,
        "atr": body.atr or 0,
        "date": body.date or datetime.date.today().isoformat(),
    }
    trade_id = tracker.add_trade_from_signal(signal, user_id)
    if trade_id > 0:
        return sanitize_for_json({
            "status": "added", "trade_id": trade_id, "position_size": position_size,
        })
    elif trade_id == -2:
        return sanitize_for_json({"status": "cooldown", "trade_id": -2})
    elif trade_id == -3:
        # Ölçüm disiplini: sinyal barının ertesi açılışı (t+1 open) geçti —
        # bu giriş artık doğrulanmış pattern değil, trade açılmadı.
        return sanitize_for_json({"status": "entry_window_missed", "trade_id": -3})
    else:
        return sanitize_for_json({"status": "duplicate", "trade_id": -1})


@router.get("/chart")
def get_chart_data(ticker: str = Query(...), period: str = Query("3mo")):
    """Return OHLCV + RSI + MACD + EMAs for charting."""
    try:
        fetcher = get_fetcher()
        df = fetcher.fetch_stock_data(ticker.upper(), period=period)
        if df is None or len(df) < 5:
            return {"error": f"Veri alınamadı ({ticker}). Yahoo Finance geçici olarak rate limit uygulamış olabilir — birkaç dakika sonra tekrar deneyin.", "ticker": ticker}

        import numpy as np

        close = df["Close"].astype(float)
        vol   = df["Volume"].astype(float)

        # RSI (14)
        delta = close.diff()
        gain  = delta.clip(lower=0).rolling(14).mean()
        loss  = (-delta.clip(upper=0)).rolling(14).mean()
        rs    = gain / loss.replace(0, np.nan)
        df["RSI"] = (100 - (100 / (1 + rs))).round(4)

        # MACD (12, 26, 9)
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        df["MACD"]        = (ema12 - ema26).round(4)
        df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean().round(4)
        df["MACD_hist"]   = (df["MACD"] - df["MACD_signal"]).round(4)

        # EMA 20 / 50
        df["EMA20"] = close.ewm(span=20, adjust=False).mean().round(4)
        df["EMA50"] = close.ewm(span=50, adjust=False).mean().round(4)

        # Volume MA 20
        df["Volume_MA"] = vol.rolling(20).mean().round(0)

        def safe(v):
            try:
                f = float(v)
                return None if f != f else round(f, 4)
            except Exception:
                return None

        rows = []
        for _, row in df.iterrows():
            date = str(row.get("Date", ""))[:10]
            rows.append({
                "date":        date,
                "open":        safe(row.get("Open")),
                "high":        safe(row.get("High")),
                "low":         safe(row.get("Low")),
                "close":       safe(row.get("Close")),
                "volume":      safe(row.get("Volume")),
                "rsi":         safe(row.get("RSI")),
                "macd":        safe(row.get("MACD")),
                "macd_signal": safe(row.get("MACD_signal")),
                "macd_hist":   safe(row.get("MACD_hist")),
                "ema20":       safe(row.get("EMA20")),
                "ema50":       safe(row.get("EMA50")),
                "volume_ma":   safe(row.get("Volume_MA")),
            })

        return sanitize_for_json({"ticker": ticker.upper(), "period": period, "data": rows})

    except Exception as e:
        logger.exception(f"Chart data error for {ticker}")
        return sanitize_for_json({"error": str(e), "ticker": ticker})


class ScanRequest(BaseModel):
    portfolio_value: float = 10000
    min_quality: int = 65
    top_n: int = 10
    # "auto" = GitHub/cron daily-run. UI leaves this unset so a manual look
    # around after close does not cancel the auto-track pass.
    scan_source: Optional[str] = None


def _scan_regime_and_thresholds(
    engine,
    body: ScanRequest,
    signals: list,
) -> tuple[str, float, str, int, int]:
    """
    Resolve regime for API response (including 0-signal scans via _last_regime)
    Resolve regime for API response (including 0-signal scans via _last_regime)
    and compute effective_min_quality / effective_top_n from regime+confidence.
    """
    last = getattr(engine, "_last_regime", None) or {}
    if signals:
        actual_regime = signals[0].get("market_regime", "UNKNOWN")
        regime_confidence = signals[0].get("regime_confidence", "CONFIRMED")
    else:
        actual_regime = last.get("regime", "UNKNOWN")
        regime_confidence = last.get("confidence", "CONFIRMED")

    from swing_trader.small_cap.thresholds import effective_scan_thresholds

    eff_min, eff_top = effective_scan_thresholds(
        actual_regime,
        regime_confidence,
        body.min_quality,
        body.top_n,
        regime_caps=engine.settings.regime_thresholds,
    )
    logger.info(
        "Effective thresholds: regime=%s conf=%s mult=%s → min_quality=%s top_n=%s (request %s/%s)",
        actual_regime,
        regime_confidence,
        "n/a",
        eff_min,
        eff_top,
        body.min_quality,
        body.top_n,
    )

    return actual_regime, 1.0, regime_confidence, eff_min, eff_top


def _assess_data_staleness(data_dict: dict, now=None) -> dict:
    """
    "Gelen barlar beklenen son tamamlanmış seansa ait mi?" sorusunu ölçer.

    Sağlayıcı arızalarında (2026-08-04: yfinance tüm piyasa için son barı
    OHLC=NaN döndürdü) NaN-guard son barı düşürür ve sistem sessizce bir/iki
    seans eski veriye düşer. Bu fonksiyon o durumu SAYISALLAŞTIRIR; çağıran
    taraf eşiği aşarsa taramayı durdurur.

    Neden çoğunluk (mod) barına bakıyoruz: tek tek hisselerin bar tarihi meşru
    sebeplerle geride olabilir (halt, yeni listing, düşük likidite). Sistemik
    arıza ise HERKESİ aynı tarihte bırakır — mod tam bunu yakalar.
    """
    from collections import Counter

    import pandas as pd

    from swing_trader.utils.market_calendar import last_completed_session, sessions_behind

    expected = last_completed_session(now)
    dates = []
    for df in data_dict.values():
        try:
            if df is None or len(df) == 0 or "Date" not in df.columns:
                continue
            dates.append(pd.to_datetime(df["Date"].iloc[-1]).date())
        except Exception:
            continue

    total = len(dates)
    if total == 0:
        return {"abort": False, "total": 0, "stale_count": 0, "stale_ratio": 0.0,
                "expected_session": str(expected), "dominant_bar_date": None,
                "dominant_sessions_behind": 0}

    stale_count = sum(1 for d in dates if sessions_behind(d, now) >= 1)
    dominant, _ = Counter(dates).most_common(1)[0]
    behind = sessions_behind(dominant, now)
    ratio = stale_count / total

    return {
        # Eşik MIN_FETCH_SUCCESS_RATIO ile aynı mantık: çoğunluk bozuksa dur.
        # Çoğunluğun bar tarihi de geride olmalı — yoksa tek tek gecikmeler
        # (halt/yeni listing) taramayı durdurmasın.
        "abort": ratio > STALE_ABORT_RATIO and behind >= 1,
        "total": total,
        "stale_count": stale_count,
        "stale_ratio": round(ratio, 3),
        "expected_session": str(expected),
        "dominant_bar_date": str(dominant),
        "dominant_sessions_behind": behind,
    }


def _execute_smallcap_scan(
    body: ScanRequest,
    on_progress: Optional[Callable[[int, str, str], None]] = None,
    *,
    job_id: Optional[str] = None,
    user_id: Optional[str] = None,
) -> dict:
    """Core scan logic; optional on_progress(percent, phase, message)."""
    def prog(pct: int, phase: str, message: str) -> None:
        if on_progress:
            on_progress(pct, phase, message)

    engine = get_smallcap_engine()
    fetcher = get_fetcher()

    market_session = us_market_session()
    session_warning = SESSION_WARNINGS.get(market_session)
    if session_warning:
        logger.warning("Scan session=%s: %s", market_session, session_warning)

    prog(2, "universe", "Fetching small-cap universe…")
    tickers = engine.get_small_cap_universe()
    universe_source = getattr(engine.universe_provider, "last_universe_source", None)
    logger.info(f"SmallCap universe: {len(tickers)} tickers (source={universe_source})")
    prog(6, "universe", f"Universe: {len(tickers)} tickers")

    # ── Evren devre kesicisi ──────────────────────────────────────────────
    # 2026-11-22: finvizfinance 1.7 + eski ticker yamamız her Finviz sorgusunu düşürüyordu;
    # tarama SESSİZCE 234 hisselik statik listeyle (delist hisseler dahil) koşuyordu. Statik
    # liste ölçülmüş canlı evren değil — bayat evrenle sinyal üretmek yerine dur.
    if universe_source == "static_fallback":
        errors = list(getattr(engine.universe_provider, "_last_query_errors", []) or [])
        logger.error("Universe unavailable: all Finviz queries failed (%s)", errors[:2])
        stats = {
            "reason": "universe_unavailable",
            "message": (
                "Finviz evreni alınamadı (tüm tarama sorguları hata verdi). Ölçülmüş canlı evren yerine "
                "bayat statik listeyle sinyal üretmemek için tarama durduruldu. Genelde Finviz sayfa "
                "yapısı/erişim değişikliğidir — backend loglarına bakın."
            ),
            "universe_source": universe_source,
            "universe_errors": errors[:4],
            "market_session": market_session,
        }
        if session_warning:
            stats["session_warning"] = session_warning
        return {"signals": [], "stats": stats, "market_regime": "UNKNOWN"}

    prog(8, "fetch", f"Fetching price data for {len(tickers)} tickers…")
    # 6mo (~126 bar): VCE trigger'ın >=55 bar şartına 3mo (~62 bar) tehlikeli
    # yakındı — tek eksik bar (halt, yeni listing) sessiz insufficient_data
    # reddiydi. Ölçüm harness'ı da >=60 bar kullanıyor; 6mo ikisini de bol
    # marjla karşılar. Maliyet: aynı istek sayısı, biraz büyük payload.
    data_dict = fetcher.fetch_multiple_stocks_batch(tickers, period="6mo")

    # ── Data-quality devre kesici ─────────────────────────────────────────
    # Fetch başarısı eşiğin altındaysa evren toplu bozulmuş demektir (ticker
    # corruption, kaynak arızası veya rate limit). Sessizce 3-5 hisseyle
    # taramak yerine: (1) static evrenle bir kez yeniden dene, (2) o da
    # tutmazsa taramayı açık bir hatayla bitir.
    fetch_ratio = len(data_dict) / len(tickers) if tickers else 0.0
    universe_fallback = None
    if fetch_ratio < MIN_FETCH_SUCCESS_RATIO:
        logger.error(
            "Universe data-quality failure: %d/%d tickers fetched (%.0f%%) — retrying with static universe",
            len(data_dict), len(tickers), fetch_ratio * 100,
        )
        prog(12, "fetch", "Evren verisi bozuk görünüyor — static evrenle yeniden deneniyor…")
        static_tickers = engine.get_small_cap_universe(use_finviz=False)
        static_data = fetcher.fetch_multiple_stocks_batch(static_tickers, period="3mo")
        static_ratio = len(static_data) / len(static_tickers) if static_tickers else 0.0

        if static_ratio >= MIN_FETCH_SUCCESS_RATIO:
            logger.warning(
                "Static universe fallback active: %d/%d tickers fetched",
                len(static_data), len(static_tickers),
            )
            tickers, data_dict, fetch_ratio = static_tickers, static_data, static_ratio
            universe_fallback = "static"
        else:
            # Static de başarısızsa iki kaynak birden 0'a yakın → IP rate limit;
            # değilse evren/ticker verisi bozuk → data_quality.
            rate_limited = not data_dict and not static_data
            logger.error(
                "Static fallback also failed (%d/%d) — aborting scan (%s)",
                len(static_data), len(static_tickers),
                "rate_limited" if rate_limited else "data_quality",
            )
            stats = {
                "reason": "rate_limited" if rate_limited else "data_quality",
                "message": (
                    "Yahoo Finance rate limited. 5-10 dakika bekleyip tekrar deneyin."
                    if rate_limited
                    else (
                        f"Fiyat verisi yalnızca {len(data_dict)}/{len(tickers)} ticker için alınabildi "
                        "(static evren denemesi de eşiğin altında kaldı). Evren veya veri kaynağı bozuk — "
                        "tarama sessiz '0 sinyal' üretmek yerine güvenli şekilde durduruldu. Backend loglarına bakın."
                    )
                ),
                "stocks_scanned": len(tickers),
                "stocks_with_data": len(data_dict),
                "fetch_success_ratio": round(fetch_ratio, 3),
                "market_session": market_session,
            }
            if session_warning:
                stats["session_warning"] = session_warning
            return {"signals": [], "stats": stats, "market_regime": "UNKNOWN"}

    # ── Bayatlık devre kesicisi ───────────────────────────────────────────
    # 2026-08-04: yfinance 03 Ağustos barını TÜM piyasa için OHLC=NaN / hacim
    # dolu döndürdü (14/15 örnek ticker, SPY ve AAPL dahil). NaN-guard barı
    # doğru şekilde düşürüyor ama sistem sessizce iki seans eski (31 Temmuz)
    # veriye düşüyordu: tarama, rejim tespiti (SPY) ve çıkış kontrolü hep bayat
    # barla koşuyordu. Fetch-oranı devre kesicisi bunu YAKALAMIYOR çünkü fetch
    # başarılı — eksik olan yalnız EN SON bar.
    # Sessizce bayat sinyal üretmek, hiç sinyal üretmemekten çok daha kötü:
    # eski bir kırılımı "bugünün fırsatı" sanıp t+1 girişini kaçırmış oluruz.
    stale_info = _assess_data_staleness(data_dict)
    if stale_info["abort"]:
        logger.error(
            "Stale data abort: %d/%d ticker beklenen seansın (%s) gerisinde; "
            "en yaygın bar tarihi %s (%d seans eski)",
            stale_info["stale_count"], stale_info["total"], stale_info["expected_session"],
            stale_info["dominant_bar_date"], stale_info["dominant_sessions_behind"],
        )
        stats = {
            "reason": "stale_data",
            "message": (
                f"Fiyat verisi güncel değil: hisselerin %{stale_info['stale_ratio'] * 100:.0f}'ı "
                f"{stale_info['dominant_bar_date']} barında kalmış (beklenen son seans "
                f"{stale_info['expected_session']}, {stale_info['dominant_sessions_behind']} seans eski). "
                "Veri sağlayıcısı son seansı OHLC=NaN döndürüyor. Tarama, bayat barla "
                "sahte sinyal üretmek yerine güvenli şekilde durduruldu — sağlayıcı "
                "veriyi düzeltince (genelde birkaç saat) tekrar deneyin."
            ),
            "stocks_scanned": len(tickers),
            "stocks_with_data": len(data_dict),
            "fetch_success_ratio": round(fetch_ratio, 3),
            "market_session": market_session,
            "data_as_of": stale_info["dominant_bar_date"],
            "expected_session": stale_info["expected_session"],
            "sessions_behind": stale_info["dominant_sessions_behind"],
        }
        if session_warning:
            stats["session_warning"] = session_warning
        return {"signals": [], "stats": stats, "market_regime": "UNKNOWN"}

    prog(83, "fetch", f"Price data ready: {len(data_dict)}/{len(tickers)} tickers")

    prog(84, "scan", "Running momentum engine…")

    def _scan_progress(done: int, total: int) -> None:
        # 84 → 90 bandını döngü boyunca yay. Eskiden 84'te donup döngü bitince
        # 90'a atlıyordu: kullanıcı ilerleme göremiyordu ve asılı-iş bekçisi
        # (api/scanner_jobs.py) uzun ama SAĞLIKLI bir taramayı iptal edebilirdi.
        pct = 84 + int(6 * done / max(total, 1))
        prog(pct, "scan", f"Momentum motoru: {done}/{total} hisse")

    signals = engine.scan_universe(
        tickers=list(tickers),
        data_dict=data_dict,
        portfolio_value=body.portfolio_value,
        progress_cb=_scan_progress,
    )

    # ── Huni 3. aşama telemetrisi ────────────────────────────────────────
    # Sinyal ticker'ının composite sıralamasındaki yeri + tavanın kestiği
    # ticker'lar tarama geçmişine yazılır → birkaç haftalık canlı veriyle
    # "cap, VCE adaylarını kesiyor mu?" sorusu ölçülerek cevaplanır.
    rank_info = None
    try:
        rank_info = engine.universe_provider.get_last_rank_info()
    except Exception:
        pass
    if rank_info:
        for s in signals:
            s["universe_rank"] = rank_info["ranks"].get(s.get("ticker"))
        if signals:
            logger.info(
                "Universe rank telemetry: total=%s cap=%s cut=%s | signal ranks: %s",
                rank_info["ranked_total"], rank_info["cap"], len(rank_info["cut_tickers"]),
                {s["ticker"]: s.get("universe_rank") for s in signals},
            )

    prog(90, "filter", "Filtering signals…")

    actual_regime, regime_multiplier, regime_confidence, effective_min_quality, effective_top_n = (
        _scan_regime_and_thresholds(engine, body, signals)
    )

    from swing_trader.small_cap.thresholds import select_scan_signals

    filtered = select_scan_signals(signals, effective_min_quality, effective_top_n)

    # Kıdemli swing kontrolü: son 30 günde hisse ihracı / satış kaydı (S-1/S-3/F-x/424B) var mı?
    # GÖRÜNÜR İŞARET — kapı değil (Lab v3 Ek H: H8 sağlamlık şartını geçemedi; ileri ölçülüyor).
    # SEC'e ulaşılamazsa tarama etkilenmez; işaret "bilinmiyor" kalır.
    if filtered:
        try:
            from swing_trader.data.sec_filings import recent_dilution
            dil = recent_dilution([s["ticker"] for s in filtered], last_completed_session())
            for s in filtered:
                s["dilution_filings"] = dil.get(str(s["ticker"]).upper(), [])
        except Exception as e:
            logger.warning("Dilution check unavailable: %s", e)

    # Motorun ürettiği ama eşiğin altında kaldığı için GÖSTERİLMEYEN sinyalleri
    # açıkça logla. Aksi halde motor "SMALL CAP SWING 🚀: PRCH ... Q:61" diye
    # sevinçli bir satır basıyor, kullanıcı ekranda 0 sinyal görüyor ve loglar
    # yalan söylüyormuş gibi oluyor (2026-08-03 canlı tarama).
    #
    # Not: bu sinyaller ÇÖP DEĞİL — aşağıda ForwardReturnTracker'a HAM olarak
    # kaydediliyorlar (bilerek: eşik-altı sonuç verisi olmadan eşiğin doğru
    # yerde olup olmadığını ölçemeyiz). Type S ise motor tarafında rejim
    # tabanından muaf (engine.py `_type_min_q = 0 if swing_type == 'S'`), o
    # yüzden buraya Q61 gibi düşük skorla gelebiliyor; gösterim kararını yine
    # bu tek eşik veriyor.
    _dropped = [s for s in signals if s.get("quality_score", 0) < effective_min_quality]
    if _dropped:
        logger.info(
            "Kalite eşiği Q%s: %d sinyal üretildi ama GÖSTERİLMEDİ (forward-tracker'a yine de kaydedilir) — %s",
            effective_min_quality,
            len(_dropped),
            ", ".join(
                f"{s.get('ticker')} Q{s.get('quality_score', 0):.0f} type-{s.get('swing_type', '?')}"
                for s in _dropped[:8]
            ),
        )

    try:
        regime_data = getattr(engine, "_last_regime", None)
        if regime_data:
            get_regime_storage().save_regime(regime_data)
    except Exception:
        logger.debug("Regime save skipped (non-critical)")

    reject_counts = getattr(engine, "_last_scan_reject_counts", None) or {}
    stats = {
        "stocks_scanned": len(tickers),
        "stocks_with_data": len(data_dict),
        "fetch_success_ratio": round(fetch_ratio, 3),
        "market_session": market_session,
        "bar_session": last_completed_session().isoformat(),
        "raw_signals": len(signals),
        "filtered_signals": len(filtered),
        "reject_counts": dict(sorted(reject_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "reason": "success" if filtered else "no_qualifying",
        "regime_multiplier": regime_multiplier,
        "regime_confidence": regime_confidence,
        "effective_min_quality": effective_min_quality,
        "effective_top_n": effective_top_n,
        "request_min_quality": body.min_quality,
        "request_top_n": body.top_n,
    }
    if body.scan_source:
        stats["scan_source"] = body.scan_source
    if session_warning:
        stats["session_warning"] = session_warning
    if universe_fallback:
        stats["universe_fallback"] = universe_fallback
    if universe_source:
        stats["universe_source"] = universe_source
    if rank_info:
        stats["universe_ranked_total"] = rank_info["ranked_total"]
        stats["universe_cap"] = rank_info["cap"]
        stats["universe_cut_count"] = len(rank_info["cut_tickers"])
        stats["universe_cut_tickers"] = rank_info["cut_tickers"]
        stats["signal_universe_ranks"] = {
            s["ticker"]: s.get("universe_rank") for s in signals
        }
    rd = getattr(engine, "_last_regime", None) or {}
    err = rd.get("detect_error")
    if err:
        stats["regime_detect_error"] = err

    from swing_trader.data.forward_returns import assemble_scan_membership

    scanned_members: list = []
    try:
        fallback_date = datetime.datetime.utcnow().strftime("%Y-%m-%d")
        for _df in data_dict.values():
            try:
                if _df is not None and len(_df) and "Date" in _df.columns:
                    fallback_date = str(_df["Date"].iloc[-1])[:10]
                    break
            except Exception:
                pass
        scanned_members = assemble_scan_membership(
            universe_tickers=list(tickers),
            signals=signals,
            outcomes=getattr(engine, "_last_scan_outcomes", None) or [],
            fallback_date=fallback_date,
        )
        stats["scanned_members"] = scanned_members
        stats["universe_no_signal"] = sum(
            1 for m in scanned_members if m.get("kind") == "universe"
        )
    except Exception:
        logger.debug("Scan membership snapshot skipped (non-critical)")

    # Persist scan result for future analysis (non-critical).
    try:
        get_signal_history_storage().save_run(
            job_id=job_id,
            user_id=user_id,
            portfolio_value=body.portfolio_value,
            request_min_quality=body.min_quality,
            request_top_n=body.top_n,
            effective_min_quality=effective_min_quality,
            effective_top_n=effective_top_n,
            market_regime=actual_regime,
            regime_confidence=regime_confidence,
            stats=stats,
            signals=filtered,
        )
    except Exception:
        logger.debug("Signal history save skipped (non-critical)")

    # Forward-return feedback loop (v13): queue today's signals for R3/R5/R10
    # tracking and fill any matured ones from previous days (non-critical).
    # IMPORTANT: track RAW engine signals, not the display-filtered list —
    # borderline-quality signals (e.g. Q61 under a 70 display threshold) are
    # exactly the cases we need outcome data on to validate quality buckets.
    try:
        from swing_trader.data.forward_returns import get_forward_tracker

        tracker = get_forward_tracker()
        tracker.record_signals(
            job_id,
            signals,
            effective_min_quality=effective_min_quality,
        )
        tracker.record_universe(job_id, scanned_members, regime=actual_regime)
        tracker.update_pending()
    except Exception:
        logger.debug("Forward-return tracking skipped (non-critical)")
    prog(97, "finalize", "Done")
    return sanitize_for_json({"signals": filtered, "stats": stats, "market_regime": actual_regime})


@router.post("/smallcap/start")
def start_smallcap_scan(
    body: ScanRequest,
    user_id: Optional[str] = Depends(get_current_user_id),
):
    """
    Start scan in a background thread. Returns immediately with job_id.
    Poll GET /api/scanner/smallcap/job/{job_id} until status is completed|failed.
    """
    job_id = create_exclusive_scan_job()
    if not job_id:
        active = current_scan_job_id()
        return JSONResponse(
            status_code=409,
            content={
                "detail": "A scan is already running",
                "active_job_id": active,
            },
        )

    def _run(body_inner: ScanRequest, progress_cb: Callable[[int, str, str], None]) -> dict:
        return _execute_smallcap_scan(body_inner, progress_cb, job_id=job_id, user_id=user_id)

    thread = threading.Thread(
        target=run_scan_worker,
        args=(job_id, body, _run),
        daemon=True,
        name=f"smallcap-scan-{job_id[:8]}",
    )
    thread.start()
    return {"job_id": job_id, "status": "queued"}


_DAILY_RUN_LOCK = threading.Lock()
_DAILY_RUN_STATE: dict = {}


def _keep_awake(stop: threading.Event, every: float = 30.0) -> None:
    """Arka plan koşusu sürerken makineyi uyanık tut.

    Fly, makineye gelen istek yokken birkaç dakikada makineyi askıya alıyor (auto_stop=suspend) —
    çağıran bağlantıyı kapattıysa (cron-job.org en çok 30 sn bekler) yarım kalan tarama donardı.
    Kendi açık adresimize kısa istekler proxy'den geçer ve trafik sayılır."""
    import os as _os
    import urllib.request
    app = (_os.environ.get("FLY_APP_NAME") or "").strip()
    if not app:
        return
    url = f"https://{app}.fly.dev/api/health"
    while not stop.wait(every):
        try:
            urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "daily-run-keepalive"}),
                                   timeout=10).read()
        except Exception as e:  # noqa: BLE001 — uyanık tutma en iyi çaba
            logger.debug("keep-awake ping failed: %s", e)


def _run_maintenance_locked(force: bool) -> dict:
    """Günlük bakımı tek seferde bir kez çalıştır (iki tetik aynı anda gelirse ikincisi beklemez, döner)."""
    from api.auto_scan import run_daily_maintenance
    stop = threading.Event()
    pinger = threading.Thread(target=_keep_awake, args=(stop,), daemon=True)
    pinger.start()
    started = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    _DAILY_RUN_STATE.update(running=True, started_at=started, finished_at=None, result=None, error=None)
    try:
        out = run_daily_maintenance(force=force)
        _DAILY_RUN_STATE.update(result=sanitize_for_json(out))
        return out
    except Exception as e:
        logger.exception("daily-run failed")
        _DAILY_RUN_STATE.update(error=f"{type(e).__name__}: {e}")
        raise
    finally:
        stop.set()
        _DAILY_RUN_STATE.update(running=False,
                                finished_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
        _DAILY_RUN_LOCK.release()


@router.post("/daily-run")
def daily_run(request: Request, force: bool = Query(False), wait: bool = Query(True)):
    """
    Günlük bakım tetikleyicisi — GitHub Actions cron tarafından çağrılır.

    Sırayla: PENDING onayı → çıkış kontrolü → günlük tarama.
    fly.io makinesi boşta askıya alındığı için in-process zamanlayıcılar
    çalışmıyor; bu endpoint makineyi uyandırıp işi yaptırır (7/24 makine
    maliyeti olmadan). Ayrıntılı gerekçe: api/auto_scan.run_daily_maintenance.

    Kimlik: X-Cron-Secret başlığı CRON_SECRET ortam değişkeniyle eşleşmeli.
    CRON_SECRET tanımlı değilse endpoint 503 döner (kazara açık kalmasın).

    ?wait=false → iş arka planda başlar, hemen 202 döner (cron-job.org en çok 30 sn bekler; tarama dakikalar
    sürer). Aynı anda ikinci tetik gelirse 202 "busy" döner, iş iki kez koşmaz.
    """
    import os as _os
    import hmac

    expected = (_os.environ.get("CRON_SECRET") or "").strip()
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="CRON_SECRET tanımlı değil — günlük tetikleyici devre dışı.",
        )
    provided = (request.headers.get("X-Cron-Secret") or "").strip()
    if not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Geçersiz cron secret")

    if not _DAILY_RUN_LOCK.acquire(blocking=False):
        return JSONResponse(status_code=202, content={"status": "busy", "started_at": _DAILY_RUN_STATE.get("started_at")})
    if not wait:
        # Kısa süre bekleyen tetikler (cron-job.org ≤30 sn, Supabase pg_net) için: işi al, hemen dön.
        threading.Thread(target=_run_maintenance_locked, args=(force,), daemon=True).start()
        return JSONResponse(status_code=202, content={"status": "started"})
    return sanitize_for_json(_run_maintenance_locked(force))


@router.get("/smallcap/job/{job_id}")
def get_smallcap_scan_job(job_id: str):
    """Poll scan progress / fetch result when completed."""
    data = get_job_public(job_id)
    if not data:
        raise HTTPException(status_code=404, detail="Unknown job_id")
    return data


@router.post("/smallcap")
def run_smallcap_scan(
    body: ScanRequest,
    user_id: Optional[str] = Depends(get_current_user_id),
):
    """Synchronous scan (legacy / scripts). Prefer POST /smallcap/start for UI."""
    try:
        return _execute_smallcap_scan(body, on_progress=None, job_id=None, user_id=user_id)
    except Exception as e:
        logger.exception("SmallCap scan failed")
        return sanitize_for_json(
            {
                "signals": [],
                "stats": {"reason": "error", "error": str(e)},
                "market_regime": "UNKNOWN",
                "error": str(e),
            }
        )


@router.get("/smallcap/history")
def list_smallcap_scan_history(
    limit: int = Query(20, ge=1, le=200),
    user_id: Optional[str] = Depends(get_current_user_id),
):
    """List recent saved scan runs (metadata only)."""
    rows = get_signal_history_storage().list_runs(limit=limit, user_id=user_id)
    return sanitize_for_json({"runs": rows, "count": len(rows)})


@router.get("/smallcap/history/{run_id}")
def get_smallcap_scan_history(
    run_id: int,
    user_id: Optional[str] = Depends(get_current_user_id),
):
    """Fetch one saved scan run including full signals payload."""
    row = get_signal_history_storage().get_run(run_id, user_id=user_id)
    if not row:
        raise HTTPException(status_code=404, detail="Unknown run_id")
    return sanitize_for_json(row)


@router.get("/smallcap/edge-tracking")
def get_edge_tracking(refresh: bool = Query(False)):
    """
    Live signal + universe forward-return tracking.

    Signal cohort: every engine-produced signal (display-threshold misses included).
    Universe cohort: scanned names that never became a signal (reject_reason, Q only if scored).
    Set refresh=true to fill matured R3/R5/R10 (signals first, then universe).
    """
    from swing_trader.data.forward_returns import get_forward_tracker

    tracker = get_forward_tracker()
    if refresh:
        # Batch updater handles hundreds of rows in a handful of provider calls.
        # The former 80-row cap grew a permanent backlog because a daily scan
        # often adds more universe rows than it could mature.
        tracker.update_pending(max_tickers=500)
    return sanitize_for_json(tracker.get_stats())
