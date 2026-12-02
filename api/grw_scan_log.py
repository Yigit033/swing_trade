"""Ana kural (GRW) günlük tarama günlüğü — her seansın hunisi ve kırılım veren hisseler.

NEDEN VAR (2026-12-02): GRW'nin otomatik taraması sonucunu yalnız loga yazıyordu. Ekrandaki "Geçmiş Sinyal"
sayfası eski kuralların taramasını gösterdiği için kullanıcı "0 sinyal" görüp hisse bulunamadığını sandı; oysa
GRW o hafta VRSN / DV / KNTK kırılımlarını bulmuş, piyasa düşüşte olduğu için almamıştı. Ayrıca "bu seans
zaten tarandı" kontrolü eski taramanın kaydına bakıyordu: GRW bir koşuda ertelenirse (SEC / Finviz / SPY barı
yok) aynı seans bir daha denenmiyordu. Bu günlük ikisini de çözer: ekrana kaynak olur, ertelenen seansı
yeniden denemek için tek doğruluk kaynağıdır.

Depo: Postgres ``app_settings`` (anahtar ``grw_scan_log``); DB yoksa (yerel) ``data/grw_scan_log.json``
(ya da ``GRW_SCAN_LOG_PATH``).
Hiçbir fonksiyon fırlatmaz — günlük, alım kararını asla engellememeli.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

KEY = "grw_scan_log"
KEEP = 20                                   # son 20 seans (≈ 1 ay)
_DEFAULT_LOCAL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "grw_scan_log.json")


def _local() -> str:
    return os.environ.get("GRW_SCAN_LOG_PATH") or _DEFAULT_LOCAL      # testler geçici dosyaya yönlendirir


def _load() -> List[Dict[str, Any]]:
    from swing_trader.data import settings_storage as ss
    try:
        if ss.is_enabled():
            v = ss.load_value(KEY)
        elif os.path.exists(_local()):
            with open(_local(), encoding="utf-8") as f:
                v = json.load(f)
        else:
            v = None
        return [r for r in (v or []) if isinstance(r, dict) and r.get("asof")]
    except Exception:
        logger.exception("GRW scan log unreadable")
        return []


def _save(rows: List[Dict[str, Any]]) -> bool:
    from swing_trader.data import settings_storage as ss
    try:
        if ss.is_enabled():
            return ss.save_value(KEY, rows)
        os.makedirs(os.path.dirname(_local()), exist_ok=True)
        with open(_local(), "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, default=str)
        return True
    except Exception:
        logger.exception("GRW scan log not saved")
        return False


def record(run: Dict[str, Any]) -> bool:
    """Bir seansın sonucunu yaz (aynı seansın eski kaydının yerine), en yeni ``KEEP`` seansı tut."""
    if not run.get("asof"):
        return False
    rows = [r for r in _load() if r.get("asof") != run["asof"]] + [run]
    rows.sort(key=lambda r: str(r["asof"]), reverse=True)
    return _save(rows[:KEEP])


def recent(limit: int = 10) -> List[Dict[str, Any]]:
    """En yeni seanslar önce."""
    return _load()[:limit]


def for_session(asof: str) -> Optional[Dict[str, Any]]:
    return next((r for r in _load() if r.get("asof") == asof), None)


def needs_retry(asof: str) -> bool:
    """Bu seansın GRW kararı tamamlanmadı mı (kayıt yok, ertelendi ya da çöktü)?"""
    r = for_session(asof)
    return r is None or bool(r.get("deferred") or r.get("error"))
