"""Gölge sinyaller için canlı veri kaynakları (ağ erişimi YALNIZ burada).

- SEC EDGAR günlük indeks + Form 4 XML (H4). Lab, aynı Form 4'lerin DERA çeyreklik
  tablolarını kullandı; XML ayrıştırması DERA alanlarıyla eşlenir.
- Yahoo bilanço takvimi (kim açıkladı) + ``get_earnings_dates`` (H5; lab'ın kaynağı).
- Fiyat: canlı tarayıcının fetcher'ı (yfinance auto_adjust + OHLC onarımı).
- Aday evreni: NASDAQ/NYSE resmi sembol dizini (Phase-1 CANDIDATE sınıflaması).

SEC adil kullanım: saniyede ≤10 istek; tanımlayıcı User-Agent. Varsayılan UA kişisel
bilgi içermez; ``SEC_USER_AGENT`` ortam değişkeniyle değiştirilebilir.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import Dict, Iterable, List, Optional, Set
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SEC_UA = os.environ.get("SEC_USER_AGENT") or "swing-trade-research-client admin@research-client.invalid"
_SEC_MIN_INTERVAL = 0.125          # ≤ 8 istek/sn (SEC sınırı 10)
_sec_lock = threading.Lock()
_sec_last = [0.0]


class SecIndexMissing(Exception):
    """O gün için günlük indeks yok (henüz yayımlanmadı ya da EDGAR tatili)."""


def _sec_get(url: str, timeout: int = 30, retries: int = 4) -> bytes:
    for attempt in range(retries):
        with _sec_lock:
            wait = _sec_last[0] + _SEC_MIN_INTERVAL - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            _sec_last[0] = time.monotonic()
        try:
            req = Request(url, headers={"User-Agent": SEC_UA, "Accept-Encoding": "identity"})
            with urlopen(req, timeout=timeout) as r:
                return r.read(5_000_001)
        except HTTPError as e:
            if e.code == 404:
                raise
            if e.code == 403:
                # SEC Archives olmayan dosyaya (ör. federal tatilde günlük indeks: 2026-11-11 Veterans
                # Day — NYSE açık, SEC kapalı) S3 "AccessDenied" XML'iyle 403 döner. Bu "dosya yok"dur;
                # 404 say ki H4 o günü atlasın (yoksa günde 1 gün işleyen H4 orada kilitlenirdi).
                # Gerçek engel (hız sınırı / otomasyon) farklı gövdeyle gelir → yeniden dene / yükselt.
                try:
                    body = e.read(20000) or b""
                    if body[:2] == b"\x1f\x8b":          # SEC hata gövdesini istenmese de gzip'liyor
                        import gzip
                        body = gzip.decompress(body)
                except Exception:
                    body = b""
                if b"<Code>AccessDenied</Code>" in body:
                    raise HTTPError(url, 404, "missing (S3 AccessDenied)", e.headers, None)
            if e.code in (403, 429, 500, 502, 503) and attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
                continue
            raise
        except (URLError, TimeoutError):
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
                continue
            raise
    raise RuntimeError("unreachable")


def form4_index(day: date):
    """O günün ``form.idx`` dosyasındaki tam '4' formları: (birincil yollar, erişim → tüm yollar)."""
    q = (day.month - 1) // 3 + 1
    url = f"https://www.sec.gov/Archives/edgar/daily-index/{day.year}/QTR{q}/form.{day:%Y%m%d}.idx"
    try:
        raw = _sec_get(url).decode("latin-1")
    except HTTPError as e:
        if e.code == 404:
            raise SecIndexMissing(str(day))
        raise
    paths: Dict[str, List[str]] = {}
    for line in raw.splitlines():
        if not line.startswith("4 "):             # '4/A' dahil değil (lab: DOCUMENT_TYPE == '4')
            continue
        m = re.search(r"(edgar/data/\S+\.txt)\s*$", line)
        if m:
            # Aynı dosya birden çok CIK (ihraççı + sahip) altında listelenebilir → tek indirme.
            paths.setdefault(m.group(1).rsplit("/", 1)[-1], []).append(m.group(1))
    return [v[0] for v in paths.values()], paths


def _txt(el, path: str) -> Optional[str]:
    node = el.find(path)
    if node is None:
        return None
    val = node.find("value")
    s = (val.text if val is not None else node.text) or ""
    s = s.strip()
    return s or None


def _flag(el, tag: str) -> bool:
    s = (_txt(el, tag) or "").lower()
    return s in ("1", "true", "y", "yes")


def parse_form4(raw: str, accession: str, filing_date: date) -> Optional[Dict]:
    """Form 4 tam gönderim metninden DERA-eşlenik alanlar."""
    m = re.search(r"<XML>(.*?)</XML>", raw, re.S | re.I)
    if not m:
        return None
    body = m.group(1).strip()
    try:
        root = ET.fromstring(body.encode("utf-8"))
    except ET.ParseError:
        return None
    owners = []
    for ro in root.findall("reportingOwner"):
        rel = ro.find("reportingOwnerRelationship")
        roles = []
        if rel is not None:
            for tag, name in (("isDirector", "Director"), ("isOfficer", "Officer"),
                              ("isTenPercentOwner", "TenPercentOwner"), ("isOther", "Other")):
                if _flag(rel, tag):
                    roles.append(name)
        owners.append(dict(cik=_txt(ro, "reportingOwnerId/rptOwnerCik"), relationship=",".join(roles)))
    txs = []
    for tx in root.findall("nonDerivativeTable/nonDerivativeTransaction"):
        txs.append(dict(code=_txt(tx, "transactionCoding/transactionCode"),
                        acquired=_txt(tx, "transactionAmounts/transactionAcquiredDisposedCode"),
                        shares=_txt(tx, "transactionAmounts/transactionShares"),
                        price=_txt(tx, "transactionAmounts/transactionPricePerShare")))
    return dict(form=_txt(root, "documentType"), accession=accession, filing_date=filing_date,
                symbol=_txt(root, "issuer/issuerTradingSymbol"),
                issuer_cik=_txt(root, "issuer/issuerCik"), owners=owners, transactions=txs)


def fetch_form4_filings(day: date, workers: int = 8) -> List[Dict]:
    """O günün tüm Form 4'leri (ayrıştırılmış). Hata veren tek dosya atlanır, sayılır."""
    paths, alternates = form4_index(day)

    def one(path):
        name = path.rsplit("/", 1)[-1]
        acc = name.replace(".txt", "")
        err = None
        for p in alternates.get(name, [path]):       # 404'te diğer CIK yolunu dene
            try:
                raw = _sec_get("https://www.sec.gov/Archives/" + p).decode("utf-8", "replace")
                return parse_form4(raw, acc, day)
            except HTTPError as e:
                err = e
                if e.code != 404:
                    break
            except Exception as e:                   # tek dosya hatası günü düşürmesin
                err = e
                break
        logger.debug("Form 4 fetch failed %s: %s", path, err)
        return {"error": str(err), "accession": acc, "path": path}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        out = [f for f in ex.map(one, paths) if f]
    # İkinci tur: geçici hatalar (zaman aşımı, 429/503) için bir kez daha.
    retry = [f["path"] for f in out if "error" in f and "404" not in f["error"]]
    if retry:
        time.sleep(5)
        again = {f.get("accession"): f for f in map(one, retry)}
        out = [again.get(f["accession"], f) if "error" in f else f for f in out]
    return out


# ── Bilanço (Yahoo) ─────────────────────────────────────────────────────────

def earnings_reporters(start: date, end: date) -> pd.DataFrame:
    """[start, end] aralığında bilanço açıklayanlar (Yahoo takvimi, sayfalı)."""
    import yfinance as yf
    cal = yf.Calendars(start=start.isoformat(), end=end.isoformat())
    frames, offset = [], 0
    while True:
        df = cal.get_earnings_calendar(filter_most_active=False, limit=100, offset=offset, force=True)
        if df is None or df.empty:
            break
        frames.append(df)
        if len(df) < 100 or offset > 5000:
            break
        offset += 100
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames)
    out = out[~out.index.duplicated()]
    return out


def earnings_rows(ticker: str, limit: int = 8) -> List[Dict]:
    """``get_earnings_dates`` satırları — lab/fetch_earnings_full.py ile aynı alanlar."""
    import yfinance as yf
    df = yf.Ticker(ticker).get_earnings_dates(limit=limit)
    rows = []
    if df is None or df.empty:
        return rows
    for ts, r in df.iterrows():
        def num(k):
            v = r.get(k)
            return None if v is None or pd.isna(v) else float(v)
        rows.append(dict(ts=pd.Timestamp(ts).isoformat(), est=num("EPS Estimate"),
                         rep=num("Reported EPS"), surprise=num("Surprise(%)")))
    return rows


# ── Fiyat / hisse sayısı / evren ───────────────────────────────────────────

def fetch_bars(tickers: Iterable[str], start: date, end: date) -> Dict[str, pd.DataFrame]:
    from ..data.fetcher import DataFetcher
    tickers = sorted(set(tickers))
    if not tickers:
        return {}
    return DataFetcher().fetch_multiple_stocks_batch(
        tickers, start_date=start.isoformat(),
        end_date=date.fromordinal(end.toordinal() + 1).isoformat(), min_rows=1)


def shares_outstanding(ticker: str) -> Optional[float]:
    import yfinance as yf
    try:
        v = yf.Ticker(ticker).fast_info["shares"]
        return float(v) if v else None
    except Exception:
        return None


def candidate_universe() -> Set[str]:
    """NASDAQ/NYSE hisse senedi adayları (yfinance sembolleriyle) — lab havuzunun kaynağı."""
    from ..discovery.master import fetch_snapshot
    snap, _ = fetch_snapshot()
    return {r["yfinance_symbol_candidate"] for r in snap["records"]
            if r.get("discovery_status") == "CANDIDATE" and r.get("yfinance_symbol_candidate")}


# ── H6 "Sade VCE" (Ek F): canlı ürünün KENDİ parçaları, aynı sıra ────────────

def live_vce_hits(asof: date) -> Dict:
    """Canlı evren + canlı barlar → (sert filtreler + bilanço kapısı) VE VCE tetiği.

    Canlı taramayla aynı girdiler: ``get_small_cap_universe`` (Finviz, canlı ayarlar) ve
    ``fetch_multiple_stocks_batch(period="6mo")``. ``scan_stock`` ile aynı bileşenler:
    ``filters.apply_all_filters`` (bilanço iki kaynak, bilinmiyorsa ret) ve
    ``signals.check_all_triggers``. Tetikten sonraki katmanlar (RSI, Weinstein, skor, rejim,
    top N) BİLEREK yok. Sonuç mantıksal VE olduğundan sıra yalnız maliyeti etkiler: önce tetik
    (ucuz), sonra filtreler (bilanço isteği yalnız VCE'den geçenlere).
    """
    from datetime import datetime as _dt
    from ..data.fetcher import DataFetcher
    from ..small_cap.engine import SmallCapEngine

    eng = SmallCapEngine()
    tickers = eng.get_small_cap_universe()
    source = getattr(eng.universe_provider, "last_universe_source", None)
    if source == "static_fallback":       # canlı tarama da bu durumda durur (universe_unavailable)
        return dict(hits=[], stats=dict(universe=len(tickers), universe_source=source,
                                        error="UNIVERSE_UNAVAILABLE"))
    data = DataFetcher().fetch_multiple_stocks_batch(tickers, period="6mo")
    stats = dict(universe=len(tickers), universe_source=source, fetched=len(data), current_bar=0,
                 vce=0, filter_rejects={})
    hits = []
    for t, df in data.items():
        if df is None or len(df) < 20:
            continue
        dcol = df["Date"] if "Date" in df.columns else pd.Series(df.index)
        last = pd.Timestamp(dcol.iloc[-1]).date()
        if last != asof:                       # bayat/eksik son bar → bu koşuda karar yok
            continue
        stats["current_bar"] += 1
        _, td = eng.signals.check_all_triggers(df)
        if not ((td.get("triggers") or {}).get("vce_breakout") or {}).get("passed"):
            continue
        stats["vce"] += 1
        info = eng.universe_provider.get_ticker_metadata(t) or eng.get_stock_info(t)
        ok, res = eng.filters.apply_all_filters(t, df, info, _dt(asof.year, asof.month, asof.day))
        if not ok:
            failed = next((k for k, v in (res.get("filters") or {}).items() if not v.get("passed")), "?")
            stats["filter_rejects"][failed] = stats["filter_rejects"].get(failed, 0) + 1
            continue
        tail = df.tail(20)
        from .rules import atr14
        a14 = atr14(df.reset_index(drop=True)).iloc[-1]
        hits.append(dict(ticker=t, dv20=float((tail["Close"] * tail["Volume"]).mean()),
                         close=float(df["Close"].iloc[-1]),
                         atr14=float(a14) if pd.notna(a14) else None))   # canlı H6S girişinin stop'u
    return dict(hits=hits, stats=stats)


# ── MOM "Lider rotasyonu" (Ek U): büyük hisse adayları ───────────────────────

MOM_FINVIZ_FILTERS = {"Market Cap.": "+Large (over $10bln)", "Price": "Over $7", "Average Volume": "Over 300K"}
MOM_MIN_UNIVERSE = 400      # 2026-11'de 863 hisse; bunun altı eksik sayfa demektir → karar verilmez


def mom_universe() -> Dict[str, float]:
    """Canlı büyük hisse adayları: {sembol: piyasa değeri $} (havuz L'nin piyasa değeri şartı için).

    Canlı tarayıcının yamalı Finviz sorgu yolu (``SmallCapUniverse._run_finviz_query``; ~45 sayfa, ~80 sn —
    yalnız ay sonu kararında çağrılır). Sorgu çökerse ya da sonuç ``MOM_MIN_UNIVERSE``'ten azsa {} döner:
    eksik evrenle karar vermek eldeki hisseleri yanlışlıkla "havuz dışı" diye sattırırdı; koşucu erteler.
    Fiyat ve hacim şartları koşucuda barlardan yeniden ölçülür; buradaki filtreler yalnız ön eleme.
    """
    from ..small_cap.universe import SmallCapUniverse

    u = SmallCapUniverse()
    # split: ~870 satır (2026-12) Finviz'in 1000 satır sınırına yakın → baştan iki banda bölünür (aynı sayfa sayısı)
    df = u._run_finviz_query(dict(MOM_FINVIZ_FILTERS), "MOM LARGE CAP", split=True)
    if df is None or len(df) == 0 or "Market Cap" not in df.columns:
        return {}
    out: Dict[str, float] = {}
    for t, cap in zip(df["Ticker"].astype(str).str.strip().str.upper(), df["Market Cap"]):
        c = u._parse_market_cap(cap)
        if c and c > 0:
            out[t] = float(c)
    if len(out) < MOM_MIN_UNIVERSE:
        logger.warning("MOM universe too small (%d < %d) — treated as unavailable", len(out), MOM_MIN_UNIVERSE)
        return {}
    return out


# ── GRW "Büyüme + kırılım" (Ek W): kırılım adayları + SEC büyüme verisi ───────

# VCE'nin zorunlu kıldığı şartların üst kümesi (yeni 20 günlük zirve, SMA50 üstü, gün artıda) + havuz G ön elemesi.
# Kesin şartlar (fiyat ≥ 10, hacimler, piyasa değeri ≥ 1 mlr, VCE) koşucuda barlardan yeniden ölçülür.
GRW_FINVIZ_FILTERS = {"Market Cap.": "+Small (over $300mln)", "Price": "Over $10", "Average Volume": "Over 300K",
                      "50-Day Simple Moving Average": "Price above SMA50", "20-Day High/Low": "New High",
                      "Change": "Up"}
# Finviz bu iki filtreyi SORGU ANINDAKİ güne göre uygular. Tarama kırılım gününün akşamı koşarsa doğru; ertesi gün
# (GitHub gecikmesi / yeniden deneme) koşarsa "bugün yeni zirve + bugün artıda" ister → dünün kırılımı elenir.
# 2026-12-03: REPL 2 Ara'da kırılım verdi, tarama 3 Ara öğlen koştu, Finviz'de 3 Ara yeni zirve değildi → kaçtı.
GRW_FINVIZ_SAME_DAY_ONLY = ("20-Day High/Low", "Change")


def finviz_is_late(asof: date, now=None) -> bool:
    """``asof``'tan sonraki ilk hafta içi günün 09:00 ET'si geçti mi (Finviz'in günlük filtreleri yeni güne kaydı mı)?

    Gece yarısından sonra da (gölge koşusu 00:15 ET) Finviz açılışa kadar son seansı gösterir → geç sayılmaz.
    Tatil yok sayılır: tatilde gereksiz genişler (zararsız, yalnız aday listesi büyür)."""
    from datetime import datetime, time, timedelta
    from zoneinfo import ZoneInfo
    ny = ZoneInfo("America/New_York")
    now = (now or datetime.now(ny)).astimezone(ny)
    nxt = asof + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return now >= datetime.combine(nxt, time(9, 0), tzinfo=ny)


def grw_finviz_filters(asof: date, now=None) -> Dict[str, str]:
    """Kırılım gününün akşamı: tam filtre. Geç kalınmışsa: günlük filtreler (zirve, artı) atılır — kırılımı canlı
    ``check_vce_breakout`` zaten ``asof`` barında arar; aday listesi büyür ama hiçbir kırılım kaçmaz."""
    f = dict(GRW_FINVIZ_FILTERS)
    if finviz_is_late(asof, now):
        for k in GRW_FINVIZ_SAME_DAY_ONLY:
            f.pop(k, None)
    return f


SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_CONCEPT_URL = "https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/us-gaap/{tag}.json"
_cik_cache: Dict[str, int] = {}


def _pool_fail(facts: Dict, p: Dict) -> str:
    """Havuz şartlarından ilk tutmayan (yalnız ekran notu; karar ``rules.grw_pool``'da)."""
    close, avgvol, dv = facts.get("close"), facts.get("avgvol63"), facts.get("dv20")
    if not (close is not None and np.isfinite(close) and close >= p["price_min"]):
        return "PRICE"
    if not (avgvol is not None and np.isfinite(avgvol) and avgvol > p["avgvol63_min"]):
        return "AVG_VOLUME"
    if not (dv is not None and np.isfinite(dv) and dv > p["dv20_min"]):
        return "DOLLAR_VOLUME"
    return "CAP"


def _scan_row(ticker: str, cap: float, big: bool, step: str, why: Optional[str] = None, bars=None,
              metrics: Optional[Dict] = None, **extra) -> Dict:
    """Tarama ayrıntısının bir satırı: aday nerede kaldı (``step``) ve neden (``why``) + o günün rakamları.

    step: NO_BARS (fiyat verisi gelmedi / 55 seanstan az) · STALE (son bar bu seansın değil) · NO_SIGNAL (kırılım
    da sıçrama da yok; why = kırılımın ilk tutmayan şartı) · NOT_IN_POOL (sinyal var, şirket yeterince büyük / likit
    değil) · HIT (ana kural kırılımı) · SML (küçük şirket kırılımı) · THR (hacimli sıçrama).
    """
    row: Dict = dict(t=ticker, cap=float(cap), big=bool(big), step=step)
    if why:
        row["why"] = why
    if bars is not None and len(bars) >= 2:
        c = bars["Close"].astype(float)
        last, prev = float(c.iloc[-1]), float(c.iloc[-2])
        if np.isfinite(last):
            row["close"] = round(last, 2)
            if np.isfinite(prev) and prev > 0:
                row["chg"] = round(100 * (last / prev - 1), 1)
    for src_key, key in (("squeeze_ratio", "sq"), ("breakout_level", "lvl"), ("rvol_50", "rvol")):
        v = (metrics or {}).get(src_key)
        if v:
            row[key] = float(v)
    row.update({k: v for k, v in extra.items() if v is not None})
    return row


def grw_hits(asof: date) -> Dict:
    """Havuz G'de VCE kırılımı veren hisseler: {hits: [{ticker, cap, close, low, dv20, key}], wide, stats, detail}.

    ``detail``: Finviz ön elemesinden geçen HER adayın akıbeti (``_scan_row``) — yalnız ekran; karar değişmez.

    ``wide`` (Ek AF, ana kural DIŞI, aynı sorgu ve aynı barlar): ``kind`` = SML (havuz S'de VCE kırılımı) ya da
    THR (havuz G ∪ S'de sıkışmasız hacimli sıçrama, VCE vermeyenlerde). ``hits`` ve ana kuralın huni sayıları
    (candidates … in_pool) yalnız piyasa değeri ≥ 1 mlr hisseleri sayar; küçükler ``small_candidates``'ta.

    Finviz ön elemesi → canlı 6 aylık barlar → son bar ``asof`` → havuz G (``rules.grw_pool``) VE
    ``check_vce_breakout``. ``key`` = 12 aylık getiri (aynı gün öncelik sırası; hesaplanamıyorsa 0 — lab ile aynı).
    Sorgu çökerse ``stats.error`` = UNIVERSE_UNAVAILABLE (boş sonuç ayrı şeydir: o gün kırılım yoktur).
    """
    from ..data.fetcher import DataFetcher
    from ..small_cap.signals import SmallCapSignals
    from ..small_cap.universe import SmallCapUniverse
    from . import rules

    u = SmallCapUniverse()
    u._last_query_errors = []
    filters = grw_finviz_filters(asof)
    late = len(filters) < len(GRW_FINVIZ_FILTERS)
    # Geç sorgu 1000 satırı aşar (2026-12-07: 1.120) → Finviz'in satır sınırına takılmaması için baştan bölünür
    df = u._run_finviz_query(filters, "GRW BREAKOUT", split=late)
    stats = dict(candidates=0, fetched=0, current_bar=0, vce=0, in_pool=0)
    if late:
        stats["late_universe"] = True
    if u._last_query_errors:
        return dict(hits=[], wide=[], stats=dict(stats, error="UNIVERSE_UNAVAILABLE"))
    if df is None or len(df) == 0:
        return dict(hits=[], wide=[], stats=stats)
    caps: Dict[str, float] = {}
    if "Market Cap" in df.columns:
        for t, cap in zip(df["Ticker"].astype(str).str.strip().str.upper(), df["Market Cap"]):
            c = u._parse_market_cap(cap)
            if c and c >= rules.PARAMS_SML["cap_min"]:
                caps[t] = float(c)
    big = {t for t, c in caps.items() if c >= rules.PARAMS_GRW["cap_min"]}
    stats["candidates"] = len(big)
    stats["small_candidates"] = len(caps) - len(big)
    if not caps:
        return dict(hits=[], wide=[], stats=stats)
    data = DataFetcher().fetch_multiple_stocks_batch(sorted(caps), period="6mo")
    stats["fetched"] = sum(1 for t in data if t in big)
    sig = SmallCapSignals()
    hits, wide, detail = [], [], []
    for t in sorted(set(caps) - set(data)):
        detail.append(_scan_row(t, caps[t], t in big, "NO_BARS"))
    for t, bars in data.items():
        is_big = t in big
        if bars is None or len(bars) < 55:
            if t in caps:
                detail.append(_scan_row(t, caps[t], is_big, "NO_BARS"))
            continue
        dcol = bars["Date"] if "Date" in bars.columns else pd.Series(bars.index)
        if pd.Timestamp(dcol.iloc[-1]).date() != asof:           # bayat/eksik son bar → bu koşuda karar yok
            if t in caps:
                detail.append(_scan_row(t, caps[t], is_big, "STALE",
                                        last_bar=pd.Timestamp(dcol.iloc[-1]).date().isoformat()))
            continue
        stats["current_bar"] += int(is_big)
        vce_res = sig.check_vce_breakout(bars)
        vce = bool(vce_res[0])
        metrics = vce_res[2] if len(vce_res) > 2 and isinstance(vce_res[2], dict) else {}
        thr = (not vce) and rules.check_thrust(bars)
        if not (vce or thr):
            if t in caps:
                detail.append(_scan_row(t, caps[t], is_big, "NO_SIGNAL", metrics.get("fail") or "OTHER", bars, metrics))
            continue
        stats["vce"] += int(vce and is_big)
        ok, facts = rules.grw_pool(bars, caps.get(t))
        small = False
        if not ok and not is_big:
            small, facts = rules.grw_pool(bars, caps.get(t), rules.PARAMS_SML)
        rec = dict(ticker=t, cap=caps[t], close=facts["close"], low=float(bars["Low"].iloc[-1]),
                   dv20=facts["dv20"], key=0.0)
        kind = "VCE" if vce else "THR"
        if vce and ok:
            stats["in_pool"] += 1
            hits.append(rec)
            step, why = "HIT", None
        elif vce and small:
            wide.append(dict(rec, kind="SML"))
            step, why = "SML", None
        elif thr and (ok or small):
            wide.append(dict(rec, kind="THR"))
            step, why = "THR", None
        else:
            step, why = "NOT_IN_POOL", _pool_fail(facts, rules.PARAMS_GRW if is_big else rules.PARAMS_SML)
        if t in caps:
            detail.append(_scan_row(t, caps[t], is_big, step, why, bars, metrics, sig=kind,
                                    dv20=round(float(facts["dv20"]), 0) if np.isfinite(facts["dv20"]) else None))
    if hits or wide:                                             # öncelik: Close_t / Close_{t−252} − 1
        year = fetch_bars({h["ticker"] for h in hits + wide}, date.fromordinal(asof.toordinal() - 420), asof)
        for h in hits + wide:
            b = year.get(h["ticker"])
            if b is None or len(b) == 0:
                continue
            c = b.dropna(subset=["Close"]).sort_values("Date")["Close"].astype(float)
            if len(c) > 252 and c.iloc[-253] > 0:
                h["key"] = float(c.iloc[-1] / c.iloc[-253] - 1)
    return dict(hits=hits, wide=wide, stats=stats, detail=detail)


# ── Ek AH: PBK (geri çekilme dönüşü) ve DIP (panik dibi) — gölge adayları ─────────────────────────────

WEAK_HISTORY_DAYS = 430     # 252 seans (zirve, 12 aylık getiri) + SMA200 için takvim günü payı (MOM ile aynı)
# PBK tetiğinin zorunlu kıldığı şartların üst kümesi (SMA50 > SMA200, fiyat > SMA50, gün artıda) + havuz G ∪ S ön elemesi.
PBK_FINVIZ_FILTERS = {"Market Cap.": "+Small (over $300mln)", "Price": "Over $10", "Average Volume": "Over 300K",
                      "200-Day Simple Moving Average": "SMA200 below SMA50",
                      "50-Day Simple Moving Average": "Price above SMA50", "Change": "Up"}
# Finviz bu ikisini SORGU ANINDAKİ güne göre uygular; dönüş günü 50 günlük ortalamanın hemen üstünde kapanır,
# ertesi gün altına inebilir → geç koşuda ikisi de atılır (aday listesi büyür, hiçbir sinyal kaçmaz).
PBK_FINVIZ_SAME_DAY_ONLY = ("50-Day Simple Moving Average", "Change")
DIP_MIN_CURRENT = 0.8       # büyük şirket listesinin en az bu oranında seans barı yoksa veri gelmemiştir → ertele


def _clean_bars(df) -> Optional[pd.DataFrame]:
    """Tarihe göre sıralı, kapanışı dolu barlar (``Date`` sütunlu). Boşsa None."""
    if df is None or len(df) == 0:
        return None
    x = df if "Date" in df.columns else df.reset_index().rename(columns={"index": "Date"})
    x = x.dropna(subset=["Close"]).sort_values("Date").reset_index(drop=True)
    return x if len(x) else None


def _ret_12m(bars: pd.DataFrame) -> float:
    c = bars["Close"].astype(float)
    return float(c.iloc[-1] / c.iloc[-253] - 1) if len(c) > 252 and c.iloc[-253] > 0 else 0.0


def pbk_hits(asof: date, have: Optional[Dict[str, pd.DataFrame]] = None) -> Dict:
    """Ek AH PBK: havuz G ∪ S'de geri çekilme dönüşü veren hisseler: {hits: [{ticker, cap, close, low, dv20, key}], stats}.

    Finviz ön elemesi → 13 aylık canlı barlar → son bar ``asof`` → aynı gün VCE kırılımı ya da THR sıçraması
    VERMEYEN → ``rules.check_pullback`` → havuz G ya da S. ``key`` = 12 aylık getiri (aynı gün öncelik sırası).
    ``have``: bu koşuda zaten indirilmiş 13 aylık barlar (DIP'in büyük şirketleri) — yeniden indirilmez.
    Sorgu çökerse ``stats.error`` = UNIVERSE_UNAVAILABLE.
    """
    from ..small_cap.signals import SmallCapSignals
    from ..small_cap.universe import SmallCapUniverse
    from . import rules

    u = SmallCapUniverse()
    u._last_query_errors = []
    filters = dict(PBK_FINVIZ_FILTERS)
    stats: Dict = dict(candidates=0, fetched=0, current_bar=0, other_signal=0, signals=0, in_pool=0)
    late = finviz_is_late(asof)
    if late:
        for k in PBK_FINVIZ_SAME_DAY_ONLY:
            filters.pop(k, None)
        stats["late_universe"] = True
    df = u._run_finviz_query(filters, "PBK PULLBACK", split=late)   # geç sorgu ~1.040 satır → baştan bölünür
    if u._last_query_errors:
        return dict(hits=[], stats=dict(stats, error="UNIVERSE_UNAVAILABLE"))
    if df is None or len(df) == 0 or "Market Cap" not in df.columns:
        return dict(hits=[], stats=stats)
    caps: Dict[str, float] = {}
    for t, cap in zip(df["Ticker"].astype(str).str.strip().str.upper(), df["Market Cap"]):
        c = u._parse_market_cap(cap)
        if c and c >= rules.PARAMS_PBK["cap_min"]:
            caps[t] = float(c)
    stats["candidates"] = len(caps)
    if not caps:
        return dict(hits=[], stats=stats)
    have = have or {}
    missing = sorted(t for t in caps if t not in have)
    data = dict(fetch_bars(missing, date.fromordinal(asof.toordinal() - WEAK_HISTORY_DAYS), asof)) if missing else {}
    sig, hits = SmallCapSignals(), []
    for t in sorted(caps):
        bars = _clean_bars(data.get(t) if t in data else have.get(t))
        if bars is None:
            continue
        stats["fetched"] += 1
        if pd.Timestamp(bars["Date"].iloc[-1]).date() != asof:     # bayat/eksik son bar → bu koşuda karar yok
            continue
        stats["current_bar"] += 1
        live = bars.tail(130).reset_index(drop=True)                # gece taramasının 6 aylık penceresi
        if bool(sig.check_vce_breakout(live)[0]) or rules.check_thrust(live):
            stats["other_signal"] += 1                              # o hisse GRW / SML / THR'nin
            continue
        if not rules.check_pullback(bars):
            continue
        stats["signals"] += 1
        ok, facts = rules.grw_pool(bars, caps[t])
        if not ok:
            ok, facts = rules.grw_pool(bars, caps[t], rules.PARAMS_SML)
        if not ok:
            continue
        stats["in_pool"] += 1
        hits.append(dict(ticker=t, cap=caps[t], close=facts["close"], low=float(bars["Low"].iloc[-1]),
                         dv20=facts["dv20"], key=_ret_12m(bars)))
    return dict(hits=hits, stats=stats)


def dip_hits(asof: date, caps: Dict[str, float], caps_day: date) -> Dict:
    """Ek AH DIP: havuz L'de panik dibi sinyali veren hisseler: {hits: [{ticker, cap, close, rsi2, sma200, sma50,
    dv20, key}], stats, bars}.

    ``caps`` = büyük şirket listesi {sembol: piyasa değeri}, ``caps_day`` = listenin alındığı seans. Günlük piyasa
    değeri = listedeki değer × (``asof`` kapanışı ÷ ``caps_day`` kapanışı). ``key`` = −RSI(2) (en çok satılan önce).
    ``bars`` = indirilen 13 aylık barlar (aynı koşuda PBK yeniden indirmesin). Listenin ``DIP_MIN_CURRENT``'ten azında
    ``asof`` barı varsa ``stats.error`` = NO_CURRENT_BARS (veri henüz gelmemiş).
    """
    from . import rules

    p = rules.PARAMS_DIP
    data = dict(fetch_bars(sorted(caps), date.fromordinal(asof.toordinal() - WEAK_HISTORY_DAYS), asof)) if caps else {}
    stats: Dict = dict(universe=len(caps), fetched=0, current_bar=0, in_pool=0, signals=0)
    hits, kept = [], {}
    for t in sorted(caps):
        bars = _clean_bars(data.get(t))
        if bars is None:
            continue
        stats["fetched"] += 1
        kept[t] = bars
        days = pd.to_datetime(bars["Date"]).dt.date.to_numpy()
        if days[-1] != asof:
            continue
        stats["current_bar"] += 1
        c = bars["Close"].astype(float).to_numpy()
        at = np.nonzero(days == caps_day)[0]
        cap = float(caps[t]) * (float(c[-1]) / float(c[at[0]]) if len(at) and c[at[0]] > 0 else 1.0)
        ok, facts = rules.grw_pool(bars, cap, p)
        if not ok:
            continue
        stats["in_pool"] += 1
        d = rules.dip_facts(bars)
        if not d["ok"]:
            continue
        stats["signals"] += 1
        hits.append(dict(ticker=t, cap=cap, close=d["close"], rsi2=d["rsi2"], sma200=d["sma200"], sma50=d["sma50"],
                         dv20=facts["dv20"], key=-float(d["rsi2"])))
    if caps and stats["current_bar"] < DIP_MIN_CURRENT * len(caps):
        return dict(hits=[], stats=dict(stats, error="NO_CURRENT_BARS"), bars=kept)
    return dict(hits=hits, stats=stats, bars=kept)


def _sec_cik(ticker: str) -> Optional[int]:
    if not _cik_cache:
        rows = json.loads(_sec_get(SEC_TICKERS_URL).decode("utf-8"))
        _cik_cache.update({str(v["ticker"]).upper(): int(v["cik_str"]) for v in rows.values()})
    return _cik_cache.get(str(ticker).upper())


def sec_growth_facts(ticker: str) -> Optional[Dict]:
    """Hissenin satış ve net kâr XBRL kayıtları, lab'ın companyfacts biçiminde ({"facts": {"us-gaap": {...}}}).

    Etiket bazlı uç nokta (küçük yanıtlar; toplu dosyayla aynı kayıtlar). CIK bulunamazsa None; şirket bir etiketi
    hiç kullanmadıysa SEC 404 döner → o etiket boş sayılır. Ağ hatası yükselir (koşucu kararı erteler).
    """
    from .growth import NI_TAGS, REV_TAGS

    cik = _sec_cik(ticker)
    if cik is None:
        return None
    gaap: Dict[str, Dict] = {}
    for tag in REV_TAGS + NI_TAGS:
        try:
            raw = _sec_get(SEC_CONCEPT_URL.format(cik=cik, tag=tag))
        except HTTPError as e:
            if e.code == 404:
                continue
            raise
        if len(raw) > 5_000_000:                                 # _sec_get üst sınırı: kesik JSON'u veri sayma
            raise RuntimeError(f"SEC response too large for {ticker} {tag}")
        gaap[tag] = {"units": json.loads(raw.decode("utf-8")).get("units") or {}}
    return {"facts": {"us-gaap": gaap}}


def growth_check(ticker: str, day: date) -> Dict:
    """Ek V büyüme şartı, ``day`` (sinyal günü) itibarıyla: {known, ok, quarter_end, sales_growth_pct, …}."""
    from . import growth

    facts = sec_growth_facts(ticker)
    if facts is None:
        return dict(known=False, ok=False, no_cik=True)
    return growth.growth_on(growth.quarters_table(facts), day)


def company_profile(ticker: str) -> Dict:
    """Ek Y okuma kartı için şirket bilgisi + haber başlıkları (yfinance). Hata → boş alanlar (okuma yine yazılır)."""
    import yfinance as yf

    tk = yf.Ticker(ticker)
    out: Dict = dict(info={}, news=[])
    try:
        out["info"] = dict(tk.info or {})
    except Exception as e:
        logger.warning("profile info failed for %s: %s", ticker, e)
    try:
        out["news"] = list(tk.news or [])
    except Exception as e:
        logger.warning("profile news failed for %s: %s", ticker, e)
    return out


def read_signal(ticker: str, asof: date, details: Dict, now) -> Dict:
    """Ek Y: GRW kaydına okuma notu (AL / ATLA) — kural kararlarını etkilemez."""
    from . import reading

    return reading.read_signal(ticker, asof, details, now, profile=company_profile(ticker))


def champion_trades(since: date) -> List[Dict]:
    """Canlı ürünün paper işlemleri (kapanmış, REJECTED hariç, girişi ``since`` ve sonrası).

    Salt okuma; kaynak ayrımı tutulmadığından manuel eklenen işlemler de dahildir.
    """
    from ..paper_trading.storage import PaperTradeStorage

    rows = PaperTradeStorage().get_closed_trades(limit=5000) or []
    s = since.isoformat()
    return [r for r in rows if r.get("status") != "REJECTED" and str(r.get("entry_date") or "")[:10] >= s
            and r.get("realized_pnl_pct") is not None]


def dilution_flags(rows: List[Dict]) -> Dict[str, List[Dict]]:
    """Canlı ürün işlemleri için giriş öncesi 30 günde seyreltme başvurusu: {trade_id: [..]}.

    Sinyal günü = giriş gününden önceki seans (onaylanan işlemde entry_date t+1 açılışıdır).
    """
    from ..data.sec_filings import recent_dilution
    from ..utils.market_calendar import prev_trading_day

    by_day: Dict[date, List[Dict]] = {}
    for r in rows:
        d = str(r.get("entry_date") or "")[:10]
        if not d:
            continue
        by_day.setdefault(prev_trading_day(date.fromisoformat(d)), []).append(r)
    out: Dict[str, List[Dict]] = {}
    for sd, rs in by_day.items():
        hits = recent_dilution([r["ticker"] for r in rs], sd)
        for r in rs:
            out[str(r["id"])] = hits.get(str(r["ticker"]).upper(), [])
    return out
