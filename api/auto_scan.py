"""
Zamanlanmış (kullanıcı etkileşimi gerektirmeyen) günlük SmallCap taraması.

Manuel /api/scanner/smallcap/start ile AYNI motoru, AYNI eşik anlamını
kullanır — ayrı bir "otomatik mod" mantığı değil, tetikleyicisi saat olan
bir manuel tarama. Kapanış sonrası çalışır (varsayılan 16:30 ET) çünkü:
  - fetcher._drop_incomplete_last_bar zaten dünün TAMAMLANMIŞ barına göre
    karar veriyor (saatten bağımsız karar mantığı — bkz. market_calendar).
  - Universe artık Q5/Q5b'siz (2026-07-22 recall ölçümü) tamamen dünün
    kapanışına göre hesaplanan Finviz preset'lerine dayanıyor.
  - 16:30 ET, Finviz'in günlük kolonlarının (Change/Volume/20D-High) o
    günün kapanışını yansıtacak kadar sindiği an — hem manuel "kapanış
    sonrası tara" tavsiyesiyle hem edge ölçümünün varsaydığı pencereyle
    aynı zaman dilimi.

min_quality BİLEREK Scanner UI'daki "Auto-Track" slider'ından ayrı, ayarlar
dosyasındaki (auto_scan.min_quality) sabit bir eşik kullanır — gece kimse
izlemezken hangi eşiğin geçerli olduğu, o an ekranda ne görünüyor olduğuna
(unutulmuş bir slider konumuna) bağlı olmamalı.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import date, datetime, timedelta, timezone
from typing import Any, Optional

from swing_trader.utils.market_calendar import (
    _NYSE_TZ,
    last_completed_session,
    next_trading_day,
)

logger = logging.getLogger(__name__)

# Aynı seans ikinci kez tetiklenmeyi önler (döngü kayarsa / process restart
# olursa çift tarama riski). Bilerek process-local: tek makine, tek worker.
# Asıl tekillik DB'de (scan_source=auto + bar_session) — RAM Fly suspend'de
# sıfırlanır.
_last_run_session: Optional[date] = None

_AUTO_SOURCE = "auto"


# Tek kaynak swing_trader.small_cap.thresholds — backtest de aynısını kullanır.
from swing_trader.small_cap.thresholds import auto_entry_capacity  # noqa: E402,F401


def _next_target_et(target_hour: int, target_minute: int, now: Optional[datetime] = None) -> datetime:
    """Bugün hedef saat geçtiyse yarının, geçmediyse bugünün hedef anı (ET)."""
    now_et = (now or datetime.now(tz=_NYSE_TZ)).astimezone(_NYSE_TZ)
    target_today = now_et.replace(
        hour=target_hour, minute=target_minute, second=0, microsecond=0
    )
    return target_today if now_et < target_today else target_today + timedelta(days=1)


def _parse_created_at_utc(value: str) -> Optional[datetime]:
    """created_at is stored as UTC ISO (…Z). Naive values treated as UTC."""
    if not value:
        return None
    try:
        text = str(value).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def run_covers_auto_session(
    stats: dict,
    created_at: str,
    session: date,
) -> bool:
    """
    True if this saved run is the cron/auto scan for `session`.

    Manuel taramalar (scan_source yok) sayılmaz — kapanış sonrası elle bakmak
    auto-track geçişini iptal etmesin. GitHub 21:30 + 22:30 + Cumartesi
    yakalama aynı auto taramayı üç kez koşturmasın diye yalnız auto kaydı bakılır.
    """
    if not isinstance(stats, dict):
        return False
    if stats.get("scan_source") != _AUTO_SOURCE:
        return False
    reason = stats.get("reason")
    if reason in ("stale_data", "data_quality", "rate_limited", "universe_unavailable", "error"):
        return False
    bar = stats.get("bar_session")
    if bar:
        return str(bar)[:10] == session.isoformat()
    dt = _parse_created_at_utc(created_at)
    if dt is None:
        return False
    dt_et = dt.astimezone(_NYSE_TZ)
    close = datetime(session.year, session.month, session.day, 16, 0, tzinfo=_NYSE_TZ)
    nxt = next_trading_day(session)
    next_close = datetime(nxt.year, nxt.month, nxt.day, 16, 0, tzinfo=_NYSE_TZ)
    return close <= dt_et < next_close


def session_already_auto_scanned(session: date, lookback: int = 24) -> bool:
    """DB'de bu seans için başarılı bir auto tarama var mı?"""
    try:
        from api.deps import get_signal_history_storage

        rows = get_signal_history_storage().list_recent_stats(limit=lookback)
    except Exception:
        logger.exception("Could not read scan history for session skip")
        return False
    for row in rows:
        if run_covers_auto_session(row.get("stats") or {}, row.get("created_at") or "", session):
            return True
    return False


def run_daily_maintenance(force: bool = False) -> dict:
    """
    Günlük bakım — dışarıdan (cron) tetiklenir, in-process döngüye bağımlı değil.

    NEDEN DIŞARIDAN: fly.io makinesi boşta askıya alınıyor (min_machines_running=0)
    ve askıdayken hiçbir asyncio görevi çalışmıyor. Makine yalnız gelen HTTP
    isteğiyle uyanıyor. 7/24 makine (~$6/ay) yerine GitHub Actions cron bu
    endpoint'i çağırıyor: makine uyanır, iş biter, tekrar uyur — maliyet $0.

    NEDEN GÜNDE BİR YETERLİ: strateji tamamen GÜNLÜK BAR üzerinde karar veriyor
    (stop/T1/trailing/timeout hepsi günlük bar; VCE tetiği tamamlanmış bara
    bakıyor). Kapanış sonrası tek koşu yeni bilginin tamamını görür — 5 dakikada
    bir kontrol etmek ek bilgi üretmez.

    Sıra önemli: önce pending onayı (dünkü sinyaller OPEN'a döner), sonra çıkış
    kontrolü (yeni açılanlar da dahil), en son tarama (yarının adayları).

    Tarama takvimi TAKVİM GÜNÜ değil son tamamlanmış NYSE seansıdır. GitHub
    cron Cuma 21:30 UTC'yi Cumartesi sabaha kaydırsa veya Cumartesi yakalama
    koşsa, hâlâ Cuma kapanışını tarar — `is_trading_day(today)` Cumartesi
    `not_a_trading_day` deyip Cuma'yı sonsuza kaçırıyordu.
    """
    from api.deps import get_paper_tracker
    from swing_trader.small_cap.settings_config import load_settings

    global _last_run_session
    result: dict[str, Any] = {"pending_confirmed": 0, "trades_closed": 0, "scan": "skipped"}
    now_et = datetime.now(tz=_NYSE_TZ)
    today = now_et.date()
    session = last_completed_session(now_et)
    result["date_et"] = str(today)
    result["bar_session"] = session.isoformat()

    tracker = get_paper_tracker()

    # 1) PENDING → OPEN (t+1 açılış fiyatıyla; geç koşsa da tarihsel açılışı kullanır)
    try:
        processed = tracker.confirm_pending_trades(None)
        result["pending_confirmed"] = len(processed or [])
    except Exception:
        logger.exception("Daily maintenance: pending confirm failed")
        result["pending_error"] = True

    # 2) Açık pozisyonların çıkış kontrolü (stop/T1/trailing/timeout)
    try:
        updated = tracker.update_all_open_trades(None) or []
        closed = [t for t in updated if t.get("status") not in ("OPEN", "PENDING")]
        result["trades_closed"] = len(closed)
        result["closed_tickers"] = [t.get("ticker") for t in closed]
    except Exception:
        logger.exception("Daily maintenance: exit check failed")
        result["exit_error"] = True

    # 3) Günlük tarama — son tamamlanmış seans, işlem günü takvimi değil
    try:
        settings = load_settings()
        us = settings.auto_scan
        if not us.enabled:
            result["scan"] = "disabled"
        elif not force and (_last_run_session == session or session_already_auto_scanned(session)):
            result["scan"] = "already_ran_session"
            # Eski kuralların taraması bu seansı kapsıyor ama ana kural (GRW) ertelendiyse / çöktüyse yalnız onu
            # yeniden dene — yoksa o seansın kırılımları sessizce kaybolur (api/grw_scan_log).
            if getattr(us, "strategy", None) == "GRW":
                from api import grw_scan_log
                if grw_scan_log.needs_retry(session.isoformat()):
                    run = _grw_and_log(tracker, us)
                    result["scan"] = "grw_retry"
                    result["grw"] = run.get("deferred") or run.get("error") or "ran"
        else:
            status = _run_auto_scan_once()
            result["scan"] = status
            if status == "ran":
                _last_run_session = session
    except Exception:
        logger.exception("Daily maintenance: auto-scan failed")
        result["scan"] = "error"

    logger.info("Daily maintenance done: %s", result)
    return result


def _run_auto_scan_once() -> str:
    """Senkron: mevcut manuel tarama koduyla AYNI fonksiyonu çağırır. 'ran' | 'busy'."""
    from swing_trader.small_cap.settings_config import load_settings
    from api.routers.scanner import ScanRequest, _execute_smallcap_scan
    from api.scanner_jobs import create_exclusive_scan_job, release_scan_slot
    from api.deps import get_paper_tracker

    # Manuel tarama slotunu paylaş — biri sürerken diğeri ASLA aynı anda
    # koşmasın (Finviz'e çift yük + kaynak çakışması). Slot doluysa bu
    # tetikleme sessizce atlanır; bir sonraki cron tekrar dener.
    job_id = create_exclusive_scan_job()
    if not job_id:
        logger.info("Auto-scan skipped: a manual scan is already running")
        return "busy"

    try:
        settings = load_settings()
        us = settings.auto_scan
        body = ScanRequest(
            portfolio_value=us.portfolio_value,
            min_quality=us.min_quality,
            top_n=us.top_n,
            scan_source=_AUTO_SOURCE,
        )

        logger.info(
            "Auto-scan starting (min_quality=%s top_n=%s session=%s)",
            us.min_quality,
            us.top_n,
            last_completed_session().isoformat(),
        )
        result = _execute_smallcap_scan(body, on_progress=None, job_id=job_id, user_id=None)
    finally:
        release_scan_slot(job_id)

    signals = result.get("signals", [])
    logger.info("Auto-scan complete: %d signal(s) at/above min_quality=%s", len(signals), us.min_quality)

    tracker = get_paper_tracker()
    if us.strategy == "GRW":
        _grw_and_log(tracker, us)                       # fırlatmaz → eski kurallar yine çalışır
    if us.strategy == "LEGACY" or us.legacy_control:
        _auto_track_legacy(tracker, settings, us, result, signals)
    return "ran"


def _grw_and_log(tracker, us) -> dict:
    """Ana kuralı çalıştır ve seans sonucunu tarama günlüğüne yaz (ekran + erteleme yeniden denemesi). Fırlatmaz."""
    from api import grw_scan_log

    try:
        out = _auto_track_grw(tracker, us)
    except Exception as e:
        logger.exception("Auto-scan GRW failed")
        out = dict(asof=last_completed_session().isoformat(), error=f"{e.__class__.__name__}: {e}"[:300])
    detail = out.pop("detail", None) or []              # aday aday ayrıntı: ayrı anahtara yazılır (günlük küçük kalsın)
    try:
        _wide_outcomes(out)
    except Exception:                                   # yalnız gösterim — ana kuralın kaydını asla bozmasın
        logger.exception("Auto-scan wide list failed")
    try:
        if out.get("wide") and not out.get("error"):
            out["thr"] = _auto_track_thr(tracker, us, out)
            if out["thr"].get("deferred") and not out.get("deferred"):
                out["deferred"] = "THR_" + out["thr"]["deferred"]     # seans yeniden denenir (kayıtlar idempotent)
    except Exception as e:                              # sıçrama hesabı ana kuralın kaydını bozmasın
        logger.exception("Auto-scan THR account failed")
        out["thr"] = dict(error=f"{e.__class__.__name__}: {e}"[:300])
    out["finished_at"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    out["detail_n"] = len(detail)
    grw_scan_log.record(out)
    if detail:
        grw_scan_log.record_detail(out["asof"], detail)
    return out


def _growth_note(g: dict) -> dict:
    """SEC büyüme denetiminin ekrana yazılacak özeti (satış büyümesi %, net sonuç, çeyrek sonu)."""
    keep = ("known", "ok", "quarter_end", "sales_growth_pct", "ni", "ni_prev")
    return {k: g[k] for k in keep if g.get(k) is not None}


def _wide_outcomes(out: dict) -> None:
    """Ek AF — ana kural DIŞI isabetlere (küçük şirket kırılımı SML, hacimli sıçrama THR) ekran notu yazar.

    Alım yapmaz. Her isabet için SEC büyüme şartına bakar: GROWTH_OK / GROWTH_FAIL / NO_GROWTH_DATA; SEC'e
    ulaşılamazsa UNKNOWN. Kayıt ve getiri takibi gölgede (``shadow.runner.run_wide``)."""
    from datetime import date as _date
    from swing_trader.shadow import sources as src

    asof = _date.fromisoformat(out["asof"])
    for w in out.get("wide") or []:
        try:
            g = src.growth_check(w["ticker"], asof)
            w["outcome"] = "GROWTH_OK" if g.get("ok") else ("GROWTH_FAIL" if g.get("known") else "NO_GROWTH_DATA")
            w["growth"] = _growth_note(g)
        except Exception as e:
            logger.warning("Auto-scan wide: growth check failed for %s: %s", w.get("ticker"), e)
            w["outcome"] = "UNKNOWN"
    # Ana kural isabetleri: piyasa şartı tutmadığı için büyümeye hiç bakılmamış olanlara yalnız BİLGİ notu
    # ("piyasa iyi olsaydı alınır mıydı"). Akıbet (outcome) değişmez; SEC'e ulaşılamazsa not yazılmaz.
    for t in out.get("tickers") or []:
        if t.get("growth") is not None or t.get("outcome") != "NOT_BULL":
            continue
        try:
            t["growth"] = _growth_note(src.growth_check(t["ticker"], asof))
        except Exception as e:
            logger.warning("Auto-scan GRW: growth note failed for %s: %s", t.get("ticker"), e)


def _auto_track_thr(tracker, us, out: dict) -> dict:
    """Ek AG — sıçrama hesabı: ayrı sanal hesap ('THR'), ana kural hesabına dokunmaz.

    ``out["wide"]`` içindeki THR isabetleri (büyüme notu ``_wide_outcomes``'ta yazıldı) → büyüme tamam VE SPY rejimi
    BULL ise 12 aylık getiri sırasıyla alım. Boyut, stop, çıkış ve fren ana kuralla aynı; hesap = başlangıç +
    kapanmış THR işlemlerinin net sonucu. Her isabetin ``outcome`` alanı akıbetiyle güncellenir (ADDED / NOT_BULL /
    TICKER_BUSY / NO_CASH / NO_STOP_DISTANCE / ENTRY_WINDOW / NOT_CREATED; büyüme tutmayanlar olduğu gibi kalır).
    SEC'e ulaşılamadıysa (UNKNOWN) ya da SPY barı yoksa ``deferred``.
    """
    from datetime import date as _date
    from swing_trader.paper_trading.costs import account_equity, commission_usd, round_trip_cost_pct
    from swing_trader.paper_trading.risk_rules import loss_streak_active
    from swing_trader.paper_trading.storage import strategy_of
    from swing_trader.shadow import sources as src
    from swing_trader.shadow.rules import PARAMS_THR as p
    from swing_trader.shadow.runner import _regime_on

    hits = [w for w in out.get("wide") or [] if w.get("kind") == "THR"]
    res = dict(hits=len(hits), added=[])
    if not hits:
        return res
    if any(w.get("outcome") == "UNKNOWN" for w in hits):
        return dict(res, deferred="SEC_UNAVAILABLE")
    ready = [w for w in hits if w.get("outcome") == "GROWTH_OK"]
    if not ready:
        return res
    asof = _date.fromisoformat(out["asof"])
    regime = out.get("regime")
    if not regime:
        reg = _regime_on(src.fetch_bars({"SPY", "^VIX"}, asof - timedelta(days=400), asof), "SPY", asof)
        if reg is None:
            return dict(res, deferred="SPY_BAR_MISSING")
        regime = str(reg.get("regime", "UNKNOWN")).upper()
    res["regime"] = regime
    if regime != p["buy_regime"]:
        for w in ready:
            w["outcome"] = "NOT_BULL"
        return res
    start = float(us.portfolio_value)
    try:
        closed = [t for t in (tracker.storage.get_closed_trades(limit=100_000, user_id=None) or [])
                  if t.get("user_id") is None and strategy_of(t) == "THR"]
        account = account_equity(start, closed, round_trip_cost_pct(), commission_usd())
        cold = loss_streak_active(closed, streak=int(p["cold_streak"]), cost=float(p["cost_pct"]))
    except Exception:
        logger.exception("Auto-scan THR: closed trades unavailable — start equity, half risk assumed")
        account, cold = start, True
    risk = float(p["risk_cold"] if cold else p["risk"])
    res.update(equity=account, risk_pct=round(100 * risk, 2))
    held = tracker.storage.active_notional_for_owner(None, strategy="THR")
    for w in ready:                                     # ``wide`` zaten 12 aylık getiriye göre sıralı
        ticker, price, low = w["ticker"], float(w["close"]), float(w.get("low") or 0)
        if tracker.storage.check_duplicate(ticker, user_id=None, strategy="THR"):
            w["outcome"] = "TICKER_BUSY"
            continue
        stop_dist = (price - max(low, (1 - p["max_stop"]) * price)) / price if price > 0 and low > 0 else 0.0
        if stop_dist <= 0:
            w["outcome"] = "NO_STOP_DISTANCE"
            continue
        size = int(min(p["max_frac"] * account, risk * account / stop_dist) / price)
        need = size * price
        if size < 1 or held + need > account:
            w["outcome"] = "NO_CASH"
            continue
        tid = tracker.add_trade_from_signal(dict(
            ticker=ticker, entry_price=price, date=asof.isoformat(), position_size=size, signal_low=low,
            strategy="THR", regime=regime), None)
        if tid > 0:
            res["added"].append(ticker)
            w["outcome"] = "ADDED"
            held += need
        else:
            w["outcome"] = {-1: "TICKER_BUSY", -3: "ENTRY_WINDOW"}.get(tid, "NOT_CREATED")
    logger.info("Auto-scan THR (%s, risk %.2f%%): added %s, held $%.0f of $%.0f", regime, 100 * risk, res["added"],
                held, account)
    return res


def _auto_track_grw(tracker, us) -> dict:
    """GRW "büyüme + kırılım" otomatik girişi (Lab v3 Ek W; gölge GRW ile aynı fonksiyonlar ve sıra).

    Havuz G'de VCE kırılımı (``grw_hits``) → SPY rejimi BULL → SEC büyüme şartı → 12 aylık getiri sırasıyla.
    Boyut = min(%25 × hesap, risk × hesap ÷ stop uzaklığı); risk %1, son 2 kapanan GRW işlemi zarardaysa %0.5.
    Stop = max(kırılım gününün dibi, giriş − %8) açılışta kesinleşir; adet sinyal günü kapanışıyla hesaplanır
    (emir açılıştan önce girilebilsin diye — lab açılış fiyatıyla boyutlar). Nakit sınırı, kaldıraç yok.
    Kendi sanal hesabı ('GRW'): başlangıç + kapanmış GRW işlemlerinin maliyet ve ücret sonrası sonucu.

    Dönüş ``tickers``: kırılım veren her hisse ve akıbeti (ADDED / NOT_BULL / GROWTH_FAIL / NO_GROWTH_DATA /
    TICKER_BUSY / NO_CASH / NO_STOP_DISTANCE / ENTRY_WINDOW / NOT_CREATED / DEFERRED) — ekrandaki huni için.
    """
    from swing_trader.paper_trading.costs import account_equity, commission_usd, round_trip_cost_pct
    from swing_trader.paper_trading.risk_rules import loss_streak_active
    from swing_trader.paper_trading.storage import strategy_of
    from swing_trader.shadow import sources as src
    from swing_trader.shadow.rules import PARAMS_GRW as p
    from swing_trader.shadow.runner import _regime_on

    asof = last_completed_session()
    res = src.grw_hits(asof)
    stats = dict(res.get("stats") or {})
    out = dict(asof=asof.isoformat(), detail=res.get("detail") or [],
               **{k: v for k, v in stats.items() if k != "error"})
    if stats.get("error"):
        logger.warning("Auto-scan GRW: %s — deferred to next run", stats["error"])
        return dict(out, deferred=stats["error"])
    hits = sorted(res.get("hits") or [], key=lambda h: -float(h.get("key") or 0))
    out["hits"] = len(hits)
    # Ek AF: ana kural dışı isabetler (yalnız ekran; alım yok) — büyüme notu ``_wide_outcomes``'ta eklenir
    out["wide"] = [dict(ticker=w["ticker"], kind=w["kind"], close=round(float(w["close"]), 2),
                        low=round(float(w["low"]), 4), ret_12m=round(float(w.get("key") or 0), 4), cap=float(w["cap"]))
                   for w in sorted(res.get("wide") or [], key=lambda h: -float(h.get("key") or 0))]
    fate = {h["ticker"]: "DEFERRED" for h in hits}
    notes: dict = {}                                    # hisse → ekran notu (büyüme rakamları, adet, tahmini stop)

    def done(**kw):
        tick = [dict(ticker=h["ticker"], close=round(float(h["close"]), 2), low=round(float(h["low"]), 4),
                     ret_12m=round(float(h.get("key") or 0), 4), cap=float(h["cap"]),
                     outcome=fate[h["ticker"]], **notes.get(h["ticker"], {})) for h in hits]
        return dict(out, tickers=tick, **kw)

    if not hits:
        logger.info("Auto-scan GRW: no breakout in the pool (%s)", out)
        return done()
    reg = _regime_on(src.fetch_bars({"SPY", "^VIX"}, asof - timedelta(days=400), asof), "SPY", asof)
    if reg is None:
        logger.warning("Auto-scan GRW: SPY bar for %s not available yet — deferred to next run", asof)
        return done(deferred="SPY_BAR_MISSING")
    regime = str(reg.get("regime", "UNKNOWN")).upper()
    out["regime"] = regime
    if regime != p["buy_regime"]:
        logger.info("Auto-scan GRW: SPY regime %s — %d hit(s), no entries", regime, len(hits))
        fate.update({t: "NOT_BULL" for t in fate})
        return done()
    start = float(us.portfolio_value)
    try:
        closed = [t for t in (tracker.storage.get_closed_trades(limit=100_000, user_id=None) or [])
                  if t.get("user_id") is None and strategy_of(t) == "GRW"]
        account = account_equity(start, closed, round_trip_cost_pct(), commission_usd())
        cold = loss_streak_active(closed, streak=int(p["cold_streak"]), cost=float(p["cost_pct"]))
    except Exception:
        # Geçmiş okunamazsa temkinli taraf: başlangıç tutarı + yarım risk
        logger.exception("Auto-scan GRW: closed trades unavailable — start equity, half risk assumed")
        account, cold = start, True
    risk = float(p["risk_cold"] if cold else p["risk"])
    out.update(equity=account, risk_pct=round(100 * risk, 2))
    held = tracker.storage.active_notional_for_owner(None, strategy="GRW")
    added, skipped = [], []

    def skip(ticker, why):
        skipped.append((ticker, why))
        fate[ticker] = why

    for h in hits:
        ticker, price, low = h["ticker"], float(h["close"]), float(h["low"])
        if tracker.storage.check_duplicate(ticker, user_id=None, strategy="GRW"):
            skip(ticker, "TICKER_BUSY")
            continue
        try:
            g = src.growth_check(ticker, asof)
        except Exception as e:                    # SEC'e ulaşılamadı → yanlış "veri yok" deme, sonraki koşuya bırak
            logger.warning("Auto-scan GRW: growth check failed for %s: %s — deferred", ticker, e)
            return done(added=added, skipped=skipped, deferred="SEC_UNAVAILABLE")
        notes[ticker] = dict(growth=_growth_note(g))
        if not g.get("known") or not g.get("ok"):
            skip(ticker, "GROWTH_FAIL" if g.get("known") else "NO_GROWTH_DATA")
            continue
        stop_dist = (price - max(low, (1 - p["max_stop"]) * price)) / price if price > 0 else 0.0
        if stop_dist <= 0:
            skip(ticker, "NO_STOP_DISTANCE")
            continue
        size = int(min(p["max_frac"] * account, risk * account / stop_dist) / price)
        need = size * price
        if size < 1 or held + need > account:
            skip(ticker, "NO_CASH")
            continue
        tid = tracker.add_trade_from_signal(dict(
            ticker=ticker, entry_price=price, date=asof.isoformat(), position_size=size, signal_low=low,
            strategy="GRW", regime=regime), None)
        if tid > 0:
            added.append(ticker)
            fate[ticker] = "ADDED"
            notes[ticker].update(shares=size, est_stop=round(price * (1 - stop_dist), 2))
            held += need
        else:
            skip(ticker, {-1: "TICKER_BUSY", -3: "ENTRY_WINDOW"}.get(tid, "NOT_CREATED"))
    logger.info("Auto-scan GRW (%s, risk %.2f%%): %d added %s, skipped %s, held $%.0f of $%.0f",
                regime, 100 * risk, len(added), added, skipped, held, account)
    return done(added=added, skipped=skipped)


def _auto_track_legacy(tracker, settings, us, result, signals) -> None:
    """Eski kurallar — GRW ana stratejiyken ayrı sanal hesapla KONTROL GRUBU ('LEGACY')."""
    if not signals:
        return
    regime = str(result.get("market_regime") or "UNKNOWN").upper()
    loop_policy = settings.backtest_loop
    active = tracker.storage.count_active_trades_for_owner(None, strategy="LEGACY") if regime == "CAUTION" else 0
    capacity = auto_entry_capacity(regime, loop_policy, active)
    if capacity == 0 and regime == "BEAR":
        logger.warning(
            "Auto-scan: %d signal(s) observed but no entries opened in BEAR "
            "(live policy matches backtest_loop.bear_block_new_entries)",
            len(signals),
        )
        return
    if capacity is not None:
        if capacity == 0:
            logger.info(
                "Auto-scan: CAUTION slot full (%d active, max %d); %d signal(s) research-only",
                active, loop_policy.caution_max_concurrent, len(signals),
            )
            return
        signals = signals[:capacity]

    # Nakit hesabı (kaldıraç yok — Midas'ta gerçekte açılabilecek olan): açık + bekleyen pozisyon
    # tutarı + yeni pozisyon ≤ hesap. 2026-11-22: sınır yokken paper portföy zirvede hesabın 2.8
    # katını taşıyordu (Lab v3: 19 eşzamanlı pozisyon, 28.4K$ / 10K$) — gerçekte açılamaz işlemler.
    account = float(us.portfolio_value)
    held = tracker.storage.active_notional_for_owner(None, strategy="LEGACY")
    added, skipped, no_cash = [], [], []
    for signal in signals:
        need = float(signal.get("entry_price") or 0) * int(signal.get("position_size") or 0)
        if held + need > account:
            no_cash.append(signal.get("ticker"))
            continue
        try:
            trade_id = tracker.add_trade_from_signal(signal, None)
        except Exception:
            logger.exception("Auto-scan: failed to track %s", signal.get("ticker"))
            skipped.append(signal.get("ticker"))
            continue
        if trade_id > 0:
            added.append(signal.get("ticker"))
            held += need
        else:
            skipped.append(signal.get("ticker"))

    logger.info(
        "Auto-scan auto-track: %d added (PENDING), %d skipped (duplicate/cooldown/window), "
        "%d no cash (held $%.0f of $%.0f): %s / %s / %s",
        len(added), len(skipped), len(no_cash), held, account, added, skipped, no_cash,
    )
    return


async def auto_scan_loop() -> None:
    """
    Günde bir kez, hedef ET saatinde tetikler.

    Fly'da makine askıdayken bu döngü ÖLÜDÜR — asıl tetikleyici GitHub cron.
    Makine uyanık kalırsa (debug) hafta sonu da son tamamlanmış seansı tarar;
    DB skip aynı seansı iki kez koşturmaz.
    """
    global _last_run_session
    from swing_trader.small_cap.settings_config import load_settings

    while True:
        try:
            us = (await asyncio.to_thread(load_settings)).auto_scan
            if not us.enabled:
                await asyncio.sleep(300)  # kapalıyken 5dk'da bir ayar değişmiş mi diye bak
                continue

            target = _next_target_et(us.target_hour_et, us.target_minute_et)
            wait_s = (target - datetime.now(tz=_NYSE_TZ)).total_seconds()
            if wait_s > 3600:
                # Hedefe uzun süre var — 1 saatlik dilimlerle bekle ki
                # arada auto_scan.enabled kapatılırsa/saat ayarı değişirse
                # döngü en geç 1 saat içinde yeni değeri görsün.
                await asyncio.sleep(3600)
                continue

            logger.info("Auto-scan scheduled for %s ET (in %.0f min)", target.strftime("%Y-%m-%d %H:%M"), max(wait_s, 0) / 60)
            await asyncio.sleep(max(wait_s, 0))

            session = last_completed_session()
            if _last_run_session == session:
                await asyncio.sleep(300)
                continue
            if await asyncio.to_thread(session_already_auto_scanned, session):
                _last_run_session = session
                await asyncio.sleep(300)
                continue

            status = await asyncio.to_thread(_run_auto_scan_once)
            if status == "ran":
                _last_run_session = session

        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Auto-scan loop iteration failed")
            await asyncio.sleep(300)
