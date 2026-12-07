"""
Finviz tabanlı small/mid-cap aday havuzu (evren) sağlayıcısı.

Dört sorgu koşar ve birleştirir:
  Q6/Q6b  20 günlük yeni zirve + SMA50 üstü  → VCE tetiğinin ön koşulu
  Q7/Q7b  RVOL > 2 + yeşil + SMA20 üstü      → RVOL thrust beslemesi
(small/mid ayrımı Finviz hacim eşiği bandına göre.)

Sonuç dolar-hacme göre sıralanıp ``max_scan_tickers`` tavanına kırpılır.
Finviz erişilemezse static yedek listeye düşer.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Dict, List, Optional
from datetime import datetime, timedelta

import pandas as pd

if TYPE_CHECKING:
    from .settings_config import SmallCapSettings

logger = logging.getLogger(__name__)

# ── Finviz keşif bantları — TEK KAYNAK ───────────────────────────────────
# Q6/Q6b/Q7/Q7b sorgularının "Average Volume" eşiği. Burada durmalarının sebebi
# canlı ile backtest harness'ının (scripts/backtest_live_replica.py finviz_hit)
# AYNI bandı kullanmak zorunda olması — ayrışırlarsa backtest artık ürünü ölçmez.
#
# 2026-08-03: 500K/1M → 300K/500K (ÖLÇÜLDÜ, curve-fit değil).
#   Sebep : canlı üretim ~0.6 Q80 sinyal/ay; profesyonel pratik 4-12 işlem/ay.
#   Ölçüm : scripts/analyze_signal_lab.py — 108 sinyal / 21 ay, 8 kapı tek tek
#           gevşetildi. Dolar-hacim, mcap ve fiyat kapılarını gevşetmek HİÇ ek
#           sinyal getirmedi; yalnız bu bant getirdi.
#   Sonuç : +20 sinyal (%23), ek sinyallerin EV'si +2.16%, toplam EV +2.32% →
#           +2.29% (seyrelme yok), OOS (2025-06-01) train +2.34% / test +2.25%.
#   Not   : Likidite standardı DÜŞMEDİ — motorun $5M/gün dolar-hacim hard-gate'i
#           (filters.apply_all_filters) aynen duruyor. Bu yalnız KEŞİF katmanı.
FINVIZ_MIN_AVG_VOLUME_SMALL = "Over 300K"
FINVIZ_MIN_AVG_VOLUME_MID = "Over 500K"

# ── Finviz'in 1000 satır sınırı ──────────────────────────────────────────
# Finviz, giriş yapmamış istemciye bir sorgunun yalnız İLK 1000 satırını verir: 50. sayfa (r=981) gelir, 51. sayfa
# (r=1001) Cloudflare 403 ile döner. 2026-12-07 ölçümü (aynı sorgu, tek tek istek): sayfa 50 → 1,1 sn'de geldi;
# sayfa 51 ve 56 → 5 yeniden deneme (62 sn) + 403. IP engeli DEĞİL: aynı koşuda engelden hemen sonra 44 sayfalık
# başka bir sorgu geçti. Kütüphane 51. sayfada hata fırlatır, ilk 1000 satır da gider → 1000'i aşan her sorgu
# "evren alınamadı" olur (o gün: geç kalan GRW sorgusu 1.120 satır, geç PBK sorgusu 1.040 satır → ikisi de düştü).
# Çözüm (``_finviz_rows``): sorgu 1000 satırla sınırlanır (51. sayfa hiç istenmez); sınır dolduysa sorgu AYRIK
# parçalara bölünür (piyasa değeri bantları; bant da doluysa sektörler) ve birleştirilir. Sessiz kırpma yok:
# bölünemeyen ve hâlâ dolu gelen parça hatadır.
FINVIZ_MAX_ROWS = 1000
# Finviz'in kendi tanımlarıyla tam örtüşen (boşluksuz, ayrık) bantlar.
FINVIZ_CAP_SPLITS = {
    "+Micro (over $50mln)": ("Micro ($50mln to $300mln)", "+Small (over $300mln)"),
    "+Small (over $300mln)": ("Small ($300mln to $2bln)", "Mid ($2bln to $10bln)", "+Large (over $10bln)"),
    "+Mid (over $2bln)": ("Mid ($2bln to $10bln)", "+Large (over $10bln)"),
    "+Large (over $10bln)": ("Large ($10bln to $200bln)", "Mega ($200bln and more)"),
}
FINVIZ_SECTORS = ("Basic Materials", "Communication Services", "Consumer Cyclical", "Consumer Defensive", "Energy",
                  "Financial", "Healthcare", "Industrials", "Real Estate", "Technology", "Utilities")


def finviz_query_parts(filters: Dict) -> Optional[List[Dict]]:
    """Bir sorguyu, birleşimi kendisine eşit ayrık alt sorgulara böl (bölünemiyorsa None).

    Önce piyasa değeri bandı (``FINVIZ_CAP_SPLITS``); bant zaten darsa sektör (Finviz her hisseye tek sektör verir).
    """
    bands = FINVIZ_CAP_SPLITS.get(filters.get("Market Cap."))
    if bands:
        return [dict(filters, **{"Market Cap.": b}) for b in bands]
    if filters.get("Sector", "Any") == "Any":
        return [dict(filters, Sector=s) for s in FINVIZ_SECTORS]
    return None


_TICKER_SAFE_OVERVIEW_CLS = None
_LEGACY_OVERVIEW_CLS = None
_TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")


def _upstream_parses_tickers() -> bool:
    """finvizfinance ≥1.7: Finviz'in yeni (SSR grid) sayfasını okur ve ticker'ı hücrenin
    ``data-boxover-ticker`` / ``data-ticker`` özniteliğinden alır — çift harf hatası upstream'de
    çözülmüş. Bu sürümde ``_get_table`` hücre listesi alır (BeautifulSoup satırı değil); eski
    yamamız onu ezince HER sorgu ``'list' object has no attribute 'find_all'`` ile düşüyor ve
    evren sessizce statik listeye iniyordu (2026-11-22)."""
    from finvizfinance.screener.overview import Overview
    return hasattr(Overview, "_ssr_data")


def _ticker_safe_overview_cls():
    """Kurulu finvizfinance sürümü için doğru ``Overview`` sınıfı.

    Yeni kütüphane ticker'ı zaten doğru okuyor → kütüphanenin kendi sınıfı. Eski kütüphane
    (≤1.3) → aşağıdaki ticker-güvenli yama.
    """
    global _TICKER_SAFE_OVERVIEW_CLS
    if _TICKER_SAFE_OVERVIEW_CLS is not None:
        return _TICKER_SAFE_OVERVIEW_CLS
    if _upstream_parses_tickers():
        from finvizfinance.screener.overview import Overview
        _TICKER_SAFE_OVERVIEW_CLS = Overview
    else:
        _TICKER_SAFE_OVERVIEW_CLS = _legacy_ticker_safe_overview_cls()
    return _TICKER_SAFE_OVERVIEW_CLS


def _legacy_ticker_safe_overview_cls():
    """
    ESKİ finvizfinance (≤1.3) ``Overview``'ına ticker-güvenli parse yaması (lazy import).

    Finviz (2026-07) screener tablosunun ticker hücresine logo + ilk-harf
    fallback span'i ekledi::

        <td data-boxover-ticker="ARVN">
          <a class="company-ticker"><img .../><span>A</span></a>
          <a class="tab-link">ARVN</a>
        </td>

    Kütüphanenin kullandığı ``td.text`` iki text node'u birleştirip "AARVN"
    üretiyor — 1.2.0 ve 1.3.0 dahil upstream'de düzeltilmedi. Bu subclass
    Ticker kolonunu tab-link anchor'ından okur; sırasıyla fallback:
    ``data-boxover-ticker`` attribute'u → ``td.text``.
    """
    global _LEGACY_OVERVIEW_CLS
    if _LEGACY_OVERVIEW_CLS is not None:
        return _LEGACY_OVERVIEW_CLS

    from finvizfinance.screener.overview import Overview
    try:                                                  # ≥1.7 yazımı düzeltti
        from finvizfinance.util import number_convert as number_covert
    except ImportError:
        from finvizfinance.util import number_covert

    class _TickerSafeOverview(Overview):
        @staticmethod
        def _extract_ticker(col) -> str:
            link = col.find("a", class_="tab-link")
            if link is not None:
                text = link.get_text(strip=True)
                if text:
                    return text
            attr = col.get("data-boxover-ticker")
            if isinstance(attr, str) and attr.strip():
                return attr.strip()
            return col.text.strip()

        def _get_table(self, rows, df, num_col_index, table_header, limit=-1):
            rows = rows[1:]
            if limit != -1:
                rows = rows[0:limit]

            frame = []
            for row in rows:
                cols = row.find_all("td")[1:]
                info_dict = {}
                for i, col in enumerate(cols):
                    header = table_header[i]
                    if header == "Ticker":
                        info_dict[header] = self._extract_ticker(col)
                    elif i not in num_col_index:
                        info_dict[header] = col.text
                    else:
                        info_dict[header] = number_covert(col.text)
                frame.append(info_dict)
            if len(df) == 0:
                return pd.DataFrame(frame)
            return pd.concat([df, pd.DataFrame(frame)], ignore_index=True)

    _LEGACY_OVERVIEW_CLS = _TickerSafeOverview
    return _TickerSafeOverview


def build_rank_info(df: pd.DataFrame, cap: int) -> Dict:
    """
    Tavan (cap) telemetrisi — kesilen ticker'lar tarama geçmişine yazılır ki
    "tavan bir VCE adayını kurban etti mi?" sorusu ölçülebilsin.

    df: sıralanmış DataFrame ('Ticker' kolonu zorunlu).
    """
    tickers = list(df['Ticker'])
    return {
        'ranked_total': len(tickers),
        'cap': cap,
        'ranks': {t: i + 1 for i, t in enumerate(tickers)},
        'cut_tickers': tickers[cap:],
    }


class SmallCapUniverse:
    """Finviz sorgularını koşar, birleştirir, dolar-hacme göre sıralar."""

    # Known delisted/problematic tickers to exclude
    EXCLUDED_TICKERS = {
        'BCOV', 'BGFV', 'CARA', 'GNOG', 'ZIRB', 'BBIG', 'IRNT', 'OPAD',
        'SPIR', 'CLOV', 'WISH', 'HOOD', 'LCID', 'RIVN', 'NKLA', 'WKHS',
        'FSR', 'GOEV', 'FFIE', 'MULN', 'RIDE', 'HYLN', 'ARVL', 'VLDR',
        'HCP', 'SQ', 'CERE', 'FREY', 'DTC', 'FTCH', 'ZNGA', 'VORB', 'TELL'
    }

    def __init__(self, config: Dict = None, settings: Optional[SmallCapSettings] = None):
        self.config = config or {}
        if settings is not None:
            self._settings = settings
        else:
            from .settings_config import load_settings

            self._settings = load_settings()
        self._us = self._settings.universe_scan
        self._cache = None
        self._cache_time = None
        self._cache_cap: Optional[int] = None
        self._finviz_df_cache: Optional[pd.DataFrame] = None
        self._last_rank_info: Optional[Dict] = None
        self._last_query_errors: List[str] = []
        # finviz | finviz+static (sakin piyasa, tasarlanmış birleşim) | static (Finviz kapalı)
        # | static_fallback (Finviz sorguları ÇÖKTÜ — tarayıcı durur) | None (henüz çekilmedi)
        self.last_universe_source: Optional[str] = None
        logger.info("SmallCapUniverse initialized (settings-backed scan + ranking)")

    def get_last_rank_info(self) -> Optional[Dict]:
        """Son Finviz fetch'inin sıralama/tavan telemetrisi (static path'te None)."""
        return self._last_rank_info

    def _parse_volume(self, value) -> float:
        """Parse volume string like '1.5M' or '500K' to numeric"""
        try:
            if isinstance(value, (int, float)):
                return float(value)
            if isinstance(value, str):
                value = value.replace(',', '')
                if 'M' in value:
                    return float(value.replace('M', '')) * 1_000_000
                elif 'K' in value:
                    return float(value.replace('K', '')) * 1_000
                elif 'B' in value:
                    return float(value.replace('B', '')) * 1_000_000_000
                else:
                    return float(value)
            return 0.0
        except Exception:
            return 0.0

    def _parse_market_cap(self, value) -> float:
        """Parse market cap string to numeric"""
        try:
            if isinstance(value, (int, float)):
                return float(value)
            if isinstance(value, str):
                value = value.replace(',', '').replace('$', '').strip()
                if 'B' in value:
                    return float(value.replace('B', '')) * 1_000_000_000
                elif 'M' in value:
                    return float(value.replace('M', '')) * 1_000_000
                elif 'K' in value:
                    return float(value.replace('K', '')) * 1_000
                else:
                    return float(value)
            return 0.0
        except Exception:
            return 0.0

    def _finviz_rows(self, filters_dict: Dict, label: str, split: bool = False) -> pd.DataFrame:
        """Sorgunun TÜM satırları; Finviz'in 1000 satır sınırı dolarsa ayrık parçalara bölüp birleştirir.

        ``split=True``: sonucun büyük olduğu baştan biliniyor (ör. geç kalan tarama) → bölünmemiş sorgu hiç
        atılmaz (50 sayfa boşa gitmez). Hata fırlatır (yakalayan: ``_run_finviz_query``).
        """
        if not split:
            foverview = _ticker_safe_overview_cls()()
            foverview.set_filter(filters_dict=filters_dict)
            df = foverview.screener_view(verbose=0, limit=FINVIZ_MAX_ROWS)
            if df is None or len(df) == 0:
                return pd.DataFrame()
            if len(df) < FINVIZ_MAX_ROWS:
                return df
            logger.info(f"  [{label}] hit the {FINVIZ_MAX_ROWS}-row cap — splitting the query")
        parts = finviz_query_parts(filters_dict)
        if not parts:
            raise ValueError(f"more than {FINVIZ_MAX_ROWS} rows and the query cannot be split further "
                             "— the result would be incomplete")
        frames = []
        for part in parts:
            changed = next(v for k, v in part.items() if filters_dict.get(k) != v)
            sub = self._finviz_rows(part, f"{label} / {changed}")
            if len(sub) > 0:
                frames.append(sub)
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True).drop_duplicates(subset="Ticker", keep="first")

    def _run_finviz_query(self, filters_dict: Dict, label: str, split: bool = False) -> pd.DataFrame:
        """Run a single Finviz screener query and return DataFrame.

        Hata (ağ / ayrıştırma) ``_last_query_errors``'a yazılır: "0 sonuç" (sakin piyasa) ile
        "sorgu çöktü" ayrı şeyler — ikincisi tarama durdurma kararına girer.
        ``split``: bkz. ``_finviz_rows`` (1000 satır sınırı).
        """
        try:
            df = self._finviz_rows(filters_dict, label, split=split)

            if df is None or len(df) == 0:
                logger.info(f"  [{label}] returned 0 results")
                return pd.DataFrame()

            # Ticker bütünlüğü: Finviz sayfa yapısı değişince ticker bozulabiliyor (2026-07
            # "AARVN"). Geçersizleri at; hepsi geçersizse sorgu çökmüş say.
            tick = df['Ticker'].astype(str).str.strip().str.upper()
            ok = tick.map(lambda t: bool(_TICKER_RE.match(t)))
            if not ok.all():
                logger.warning(f"  [{label}] {int((~ok).sum())} invalid tickers dropped: {list(tick[~ok])[:5]}")
                if not ok.any():
                    raise ValueError("all tickers invalid — Finviz page layout changed?")
                df = df[ok.values]

            logger.info(f"  [{label}] returned {len(df)} tickers")
            return df

        except Exception as e:
            logger.warning(f"  [{label}] query failed: {e}")
            self._last_query_errors.append(f"{label}: {e}"[:200])
            return pd.DataFrame()

    def get_finviz_universe(self, max_tickers: Optional[int] = None) -> List[str]:
        """Dört Finviz sorgusunu koş, birleştir, dolar-hacme göre sırala, tavana kırp."""
        try:
            cap = self._us.max_scan_tickers if max_tickers is None else max_tickers
            self._last_rank_info = None  # başarısız fetch'te bayat telemetri kalmasın
            self._last_query_errors = []
            logger.info("Fetching small-cap universe from Finviz (v3.0 optimized)...")

            frames: List[pd.DataFrame] = []

            # DÖRT AKTİF SORGU: Q6/Q6b (20g yeni zirve — VCE'nin ön koşulu) ve
            # Q7/Q7b (RVOL patlaması — RVOL thrust'ın beslemesi). Small ve mid
            # bantları ayrı çünkü Finviz hacim eşiği bandına göre değişiyor.
            # Kaldırılmış sorguların (Q1-Q5) ölçüm gerekçeleri: GATE_AUDIT.md +
            # scripts/measure_universe_recall.py. Kodları git geçmişinde.
            q6_filters = {
                'Market Cap.': 'Small ($300mln to $2bln)',
                'Price': 'Over $7',
                'Country': 'USA',
                'Average Volume': FINVIZ_MIN_AVG_VOLUME_SMALL,
                '50-Day Simple Moving Average': 'Price above SMA50',
                '20-Day High/Low': 'New High',
            }
            df6 = self._run_finviz_query(q6_filters, "20D NEW HIGH (small)")
            if len(df6) > 0:
                frames.append(df6)

            # Mid bandı da aynı ölçümle gevşetildi: 'Over 1M' → 'Over 500K'
            # (harness'ın topladığı bant: small 300K / mid 500K).
            q6b_filters = {
                'Market Cap.': 'Mid ($2bln to $10bln)',
                'Price': 'Over $7',
                'Country': 'USA',
                'Average Volume': FINVIZ_MIN_AVG_VOLUME_MID,
                '50-Day Simple Moving Average': 'Price above SMA50',
                '20-Day High/Low': 'New High',
            }
            df6b = self._run_finviz_query(q6b_filters, "20D NEW HIGH (mid)")
            if len(df6b) > 0:
                frames.append(df6b)

            # ============================================================
            # QUERY 7: RVOL THRUST FEED (v14 — 2026-07-26)
            # İkinci sinyal pathway'i RVOL thrust'ı besler (signals.py
            # check_rvol_thrust): anormal hacim + yeşil + MA20 üstü. Q6/Q6b
            # "20g yeni zirve" ister; RVOL thrust hisse ZİRVEDE OLMADAN da
            # ateşleyebildiği için Q6/Q6b onun %25'ini kaçırıyordu — ve ölçümde
            # o kaçırılan %25, yakalananlardan DAHA İYİ edge veriyordu (exit-EV
            # +3.08% vs +1.34%, WR %67 vs %60). Bu sorgu o boşluğu kapatır.
            # Finviz karşılığı: RelVol>2 + Change:Up + SMA20 üstü. Canlı testte
            # dar (bugün 2+9=11 ticker) — tarama maliyeti ihmal edilebilir, çöp
            # patlaması yok. Motorun RVOL thrust trigger'ı (RelVol>=2.5) son
            # kararı verir; bu sorgu yalnız aday havuzunu besler.
            # ============================================================
            # Hacim bandı Q6 ile aynı ölçüme göre gevşetildi (500K → 300K).
            q7_filters = {
                'Market Cap.': 'Small ($300mln to $2bln)',
                'Price': 'Over $7',
                'Country': 'USA',
                'Average Volume': FINVIZ_MIN_AVG_VOLUME_SMALL,
                'Relative Volume': 'Over 2',
                'Change': 'Up',
                '20-Day Simple Moving Average': 'Price above SMA20',
            }
            df7 = self._run_finviz_query(q7_filters, "RVOL THRUST (small)")
            if len(df7) > 0:
                frames.append(df7)

            q7b_filters = {
                'Market Cap.': 'Mid ($2bln to $10bln)',
                'Price': 'Over $7',
                'Country': 'USA',
                'Average Volume': FINVIZ_MIN_AVG_VOLUME_MID,
                'Relative Volume': 'Over 2',
                'Change': 'Up',
                '20-Day Simple Moving Average': 'Price above SMA20',
            }
            df7b = self._run_finviz_query(q7b_filters, "RVOL THRUST (mid)")
            if len(df7b) > 0:
                frames.append(df7b)

            # ============================================================
            # MERGE & DEDUPLICATE
            # ============================================================
            if not frames:
                logger.warning("All Finviz queries returned empty")
                return []

            df = pd.concat(frames, ignore_index=True)
            df['Ticker'] = df['Ticker'].astype(str).str.strip().str.upper()
            df = df.drop_duplicates(subset='Ticker', keep='first')

            logger.info(f"Merged universe: {len(df)} unique tickers")

            # ============================================================
            # POST-FILTERS (code-level precision)
            # ============================================================
            # Remove excluded tickers
            df = df[~df['Ticker'].isin(self.EXCLUDED_TICKERS)]

            pmin, pmax = self._us.post_filter_price_min, self._us.post_filter_price_max
            if 'Price' in df.columns:
                px = pd.to_numeric(df['Price'], errors='coerce')
                df = df[(px >= pmin) & (px <= pmax)]

            if len(df) == 0:
                logger.warning("All tickers filtered out after post-processing")
                return []

            # Sıralama: DOLAR-HACİM (fiyat × hacim), en likit önce.
            # Tek işi tavan bağladığında hangi adayların taranacağını seçmek.
            # Neden likidite: measure_price_band.py kesişim testi (fiyat sabit,
            # likidite değişken) likit grupta +3.31% / illikitte −2.14% verdi.
            df['dollar_volume'] = (
                df['Volume'].apply(self._parse_volume)
                * pd.to_numeric(df.get('Price'), errors='coerce').fillna(15.0)
            )
            df = df.sort_values('dollar_volume', ascending=False)
            tickers = df['Ticker'].head(cap).tolist()

            # Tavan telemetrisi → scanner stats. Tavan bağlaması ANORMAL
            # (15/15 taramada bağlamadı), o yüzden WARNING.
            self._last_rank_info = build_rank_info(df, cap)
            if self._last_rank_info['cut_tickers']:
                logger.warning(
                    "Universe cap BAĞLADI: %d ticker tavanın (%d) altında kaldı — "
                    "en düşük dolar-hacimliler kesildi: %s",
                    len(self._last_rank_info['cut_tickers']), cap,
                    self._last_rank_info['cut_tickers'][:15],
                )

            # Log diagnostics
            top_cols = ['Ticker', 'Price', 'Change', 'Volume', 'dollar_volume']
            available_cols = [c for c in top_cols if c in df.columns]
            top_10 = df.head(10)[available_cols]
            logger.info(f"Top 10 by dollar volume:\n{top_10.to_string()}")
            logger.info(
                f"Selected {len(tickers)} tickers by dollar volume "
                f"(from {len(df)} after filters)"
            )

            # Cache full DataFrame for metadata lookup (market cap, sector, float)
            self._finviz_df_cache = df.copy()

            # Cache the results (cap must match for reuse — e.g. dashboard override 50 vs API 200)
            self._cache = tickers
            self._cache_time = datetime.now()
            self._cache_cap = cap

            return tickers

        except ImportError:
            logger.error("finvizfinance not installed. Run: pip install finvizfinance")
            return []
        except Exception as e:
            logger.error(f"Finviz screener error: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return []

    def get_ticker_metadata(self, ticker: str) -> Optional[Dict]:
        """
        Return Finviz-sourced metadata for a ticker from the cached DataFrame.

        Eliminates per-ticker yfinance/Finnhub profile calls during scans.
        Returns None if cache is empty or ticker not found.
        """
        if self._finviz_df_cache is None or len(self._finviz_df_cache) == 0:
            return None

        df = self._finviz_df_cache
        row = df[df['Ticker'] == ticker]
        if row.empty:
            return None

        r = row.iloc[0]

        mcap = self._parse_market_cap(r.get('Market Cap', 0)) if 'Market Cap' in df.columns else 0.0
        sector = str(r.get('Sector', 'Unknown') or 'Unknown') if 'Sector' in df.columns else 'Unknown'
        industry = str(r.get('Industry', 'Unknown') or 'Unknown') if 'Industry' in df.columns else 'Unknown'
        # Finviz "Float" column uses same K/M/B notation as Volume
        float_shares = self._parse_volume(r.get('Float', 0)) if 'Float' in df.columns else 0.0

        return {
            'ticker': ticker,
            'marketCap': int(mcap),
            'floatShares': int(float_shares),
            'shortName': ticker,
            'sector': sector,
            'industry': industry,
        }

    def get_static_universe(self) -> List[str]:
        """
        Quality small-cap momentum universe — 300+ diversified names.
        Covers sectors: tech, industrial, consumer, healthcare, energy, defense.
        Criteria: market cap $250M-$2.5B, avg volume >500K, established momentum names.
        Used as fallback when Finviz is unavailable.
        """
        # 2026-11-22 (Lab v3 Ek G): fiyat verisi olmayan 28 hisse çıkarıldı (üç bağımsız yfinance
        # denemesinde veri yok: satın alınan/birleşen/iflas eden). Sinyal üretemiyorlardı; yalnız her
        # taramada boşa Yahoo isteği ve hata üretiyorlardı. Birleşimin kendisi ölçüldü ve kaldı.
        static_list = [
            # === TECHNOLOGY / SEMICONDUCTORS ===
            'ACLS', 'AEIS', 'AMBA', 'COHU', 'CRDO', 'ENTG', 'FORM', 'HIMX',
            'IPGP', 'IRDM', 'KLIC', 'LSCC', 'MCHP', 'MKSI', 'POWI', 'RMBS',
            'SANM', 'SMTC', 'SYNA', 'TSEM', 'VECO', 'VICR', 'WOLF', 'SITM',
            'OSIS', 'LYTS', 'DIOD', 'AOSL', 'AMAT', 'ONTO',

            # === SOFTWARE / CLOUD / AI ===
            'APPF', 'BRZE', 'CARG', 'DOCN', 'DUOL', 'ESTC', 'GTLB',
            'HUBS', 'IONQ', 'MNDY', 'NCNO', 'PCTY', 'RAMP', 'RDDT', 'SMCI',
            'SOUN', 'TASK', 'TOST', 'VERX', 'WEAV', 'XPOF', 'AMPL',
            'BBAI', 'CXAI', 'RSKD', 'BMBL', 'LSPD', 'ENVX',

            # === DEFENSE / AEROSPACE ===
            'BWXT', 'CACI', 'DRS', 'FTAI', 'HII', 'KTOS', 'LHX', 'MRCY',
            'RKLB', 'SPCE', 'TESI', 'ACHR', 'JOBY', 'LUNR',
            'RDW', 'ASTS', 'MNTS',

            # === INDUSTRIALS / CONSTRUCTION ===
            'AAON', 'APOG', 'AWI', 'BCC', 'DY', 'EPAC', 'FELE',
            'HLIT', 'IBP', 'IESC', 'KFRC', 'LMB', 'MYRG',
            'NVT', 'POWL', 'ROAD', 'SKYW', 'SSD', 'TPC', 'WLDN',
            'MLI', 'HAYW', 'ROCK', 'SXI',

            # === ENERGY / CLEAN ENERGY / NUCLEAR ===
            'AROC', 'BORR', 'DNOW', 'FTLF', 'NNE', 'OKLO',
            'RES', 'SMR', 'SOC', 'UUUU', 'WHD', 'OII', 'PUMP', 'TRGP',
            'NEXT', 'SHLS', 'FLNC', 'BLNK', 'EVGO',

            # === HEALTHCARE / MEDICAL DEVICES ===
            'ACAD', 'ADMA', 'ALEC', 'CERT', 'HALO', 'HIMS',
            'HRMY', 'IOVA', 'LNTH', 'MDXH', 'NEOG', 'NTRA',
            'NVAX', 'PRCT', 'PRTA', 'PTGX', 'RDNT', 'ROIV', 'VCEL',
            'VRDN', 'BCAB', 'CRSP', 'NBIX', 'PCVX', 'VKTX',

            # === CONSUMER / RESTAURANTS / RETAIL ===
            'BOOT', 'CAKE', 'CAVA', 'CELH', 'CHEF', 'EAT', 'ELF',
            'FIGS', 'FIZZ', 'GRBK', 'JACK', 'KRUS', 'LOCO', 'PLAY', 'PTLO',
            'RVLV', 'SFM', 'SHAK', 'USPH', 'VITL', 'WING', 'XPOF', 'BROS',
            'TXRH', 'NCLH', 'HGV', 'OUST', 'LOVE',

            # === FINANCIAL / FINTECH ===
            'ARIS', 'AVNT', 'CATY', 'ESAB', 'EVTC', 'FCNCA', 'FULT', 'HCI',
            'HFWA', 'IIIV', 'MGNI', 'NMIH', 'PAYO', 'PLMR',             'STEP', 'TBBK', 'TNET', 'TPVG', 'WSFS', 'CUBI', 'NBTB', 'FFBC',

            # === MATERIALS / SPECIALTY ===
            'AXTI', 'HWKN', 'KALU', 'MTRN', 'NGVT', 'PRIM', 'SXC',
            'USLM', 'WDFC', 'WTS', 'FWRD', 
            # === MOMENTUM / BREAKOUT NAMES (current cycle) ===
            'AEHR', 'NNE', 'SMR', 'OKLO', 'IONQ', 'RKLB',
            'SOFI', 'PLTR', 'ACHR', 'BBAI', 'SOUN', 'SMCI', 'CRDO',
            'NVAX', 'HIMS', 'CAVA', 'ELF', 'CELH', 'RDDT',
        ]

        # Filter out excluded & deduplicate
        seen = set()
        unique = []
        for t in static_list:
            if t not in self.EXCLUDED_TICKERS and t not in seen:
                seen.add(t)
                unique.append(t)

        logger.info(f"Static universe: {len(unique)} tickers")
        return unique

    def get_universe(
        self,
        use_finviz: Optional[bool] = None,
        max_tickers: Optional[int] = None,
        force_refresh: bool = True,
    ) -> List[str]:
        """
        Get small-cap universe from best available source.

        Args:
            use_finviz: If True, try Finviz first; None → ``universe_scan.use_finviz``.
            max_tickers: Cap; None → ``universe_scan.max_scan_tickers``.
            force_refresh: If False, may reuse in-memory cache when within TTL.

        Returns:
            List of ticker symbols sorted by dollar volume (most liquid first)
        """
        us = self._us
        uf = us.use_finviz if use_finviz is None else use_finviz
        cap = us.max_scan_tickers if max_tickers is None else max_tickers

        cache_mins = us.cache_duration_minutes
        if (
            cache_mins > 0
            and not force_refresh
            and self._cache
            and self._cache_time
            and self._cache_cap == cap
            and datetime.now() - self._cache_time < timedelta(minutes=cache_mins)
        ):
            logger.info(f"Using cached universe ({len(self._cache)} tickers, cap={cap})")
            return self._cache[:cap]

        logger.info("Fetching FRESH liquidity-ranked universe (cache bypassed)")

        if uf:
            self._last_query_errors = []
            finviz_tickers = self.get_finviz_universe(cap)
            min_skip = us.min_finviz_tickers_skip_static_merge
            if len(finviz_tickers) >= min_skip:
                self.last_universe_source = "finviz"
                return finviz_tickers
            # Finviz'den HİÇ ticker yok → evren alınamadı. Dört sorgunun (20g zirve + RVOL patlaması,
            # small + mid) aynı anda 0 dönmesi pratikte olmaz (en durgun günde bile ~20 geliyor);
            # olduğunda sebep sayfa/erişim değişikliğidir: finvizfinance 1.5 yeni Finviz sitesinde
            # HATA VERMEDEN boş dönüyordu, 1.7 + eski yamamız hata veriyordu — ikisinde de tarama
            # sessizce 234 hisselik bayat statik listeyle koştu (Kasım 2026). Tarayıcı bu durumda
            # durur (reason=universe_unavailable). 1–29 ticker → sakin piyasa, tasarlanmış birleşim.
            self.last_universe_source = "static_fallback" if not finviz_tickers else "finviz+static"
            logger.warning(
                "Finviz returned only %s tickers (< min_finviz_tickers_skip_static_merge=%s), merging with static",
                len(finviz_tickers),
                min_skip,
            )
            static = self.get_static_universe()
            merged = list(dict.fromkeys(finviz_tickers + static))
            # Static merge sıralamayı bozar — rank telemetrisi bu evren için geçersiz
            self._last_rank_info = None
            return merged[:cap]

        self._last_rank_info = None  # static path: dolar-hacim sıralaması yok
        self.last_universe_source = "static"
        return self.get_static_universe()[:cap]

