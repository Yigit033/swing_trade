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
# Tarama ayrıntısı (her adayın nerede kaldığı): ayrı anahtar — ana günlük her ana sayfa açılışında okunur, küçük
# kalmalı. Seans başına birkaç yüz kısa satır; son 10 seans.
DETAIL_KEY = "grw_scan_detail"
KEEP_DETAIL = 10
_DEFAULT_LOCAL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "grw_scan_log.json")


def _local() -> str:
    return os.environ.get("GRW_SCAN_LOG_PATH") or _DEFAULT_LOCAL      # testler geçici dosyaya yönlendirir


def _local_for(key: str) -> str:
    return _local() if key == KEY else os.path.join(os.path.dirname(_local()), key + ".json")


def _load(key: str = KEY) -> List[Dict[str, Any]]:
    from swing_trader.data import settings_storage as ss
    try:
        if ss.is_enabled():
            v = ss.load_value(key)
        elif os.path.exists(_local_for(key)):
            with open(_local_for(key), encoding="utf-8") as f:
                v = json.load(f)
        else:
            v = None
        return [r for r in (v or []) if isinstance(r, dict) and r.get("asof")]
    except Exception:
        logger.exception("GRW scan log unreadable (%s)", key)
        return []


def _save(rows: List[Dict[str, Any]], key: str = KEY) -> bool:
    from swing_trader.data import settings_storage as ss
    try:
        if ss.is_enabled():
            return ss.save_value(key, rows)
        os.makedirs(os.path.dirname(_local_for(key)), exist_ok=True)
        with open(_local_for(key), "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, default=str)
        return True
    except Exception:
        logger.exception("GRW scan log not saved (%s)", key)
        return False


def record(run: Dict[str, Any]) -> bool:
    """Bir seansın sonucunu yaz (aynı seansın eski kaydının yerine), en yeni ``KEEP`` seansı tut."""
    if not run.get("asof"):
        return False
    rows = [r for r in _load() if r.get("asof") != run["asof"]] + [run]
    rows.sort(key=lambda r: str(r["asof"]), reverse=True)
    return _save(rows[:KEEP])


def record_detail(asof: str, rows: List[Dict[str, Any]]) -> bool:
    """Bir seansın aday aday ayrıntısını yaz (aynı seansın eskisinin yerine), en yeni ``KEEP_DETAIL`` seansı tut."""
    if not asof or not rows:
        return False
    kept = [r for r in _load(DETAIL_KEY) if r.get("asof") != asof] + [dict(asof=asof, rows=rows)]
    kept.sort(key=lambda r: str(r["asof"]), reverse=True)
    return _save(kept[:KEEP_DETAIL], DETAIL_KEY)


def detail_for(asof: str) -> Optional[List[Dict[str, Any]]]:
    """Seansın aday satırları; kayıt yoksa None (özellik eklenmeden önceki seanslar)."""
    r = next((r for r in _load(DETAIL_KEY) if r.get("asof") == asof), None)
    return list(r.get("rows") or []) if r else None


def recent(limit: int = 10) -> List[Dict[str, Any]]:
    """En yeni seanslar önce."""
    return _load()[:limit]


def for_session(asof: str) -> Optional[Dict[str, Any]]:
    return next((r for r in _load() if r.get("asof") == asof), None)


def needs_retry(asof: str) -> bool:
    """Bu seansın GRW kararı tamamlanmadı mı (kayıt yok, ertelendi ya da çöktü)?"""
    r = for_session(asof)
    return r is None or bool(r.get("deferred") or r.get("error"))
