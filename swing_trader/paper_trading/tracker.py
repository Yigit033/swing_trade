"""
Paper Trading Tracker - Position tracking and exit detection logic.

V4 Improvements (over V3):
- Stop at confirmation: 2.5 ATR with type-specific caps (was 1.5, then 1.0)
- Target at confirmation: 2R (was 3R — unrealistic for swing timeframe)
- Trailing stop: chandelier (peak − 3 ATR), activates after 1.5 ATR gain
- Same-bar ordering: check stop BEFORE updating trail (was inverted)
- Timeout uses trading days (was calendar days including weekends)
- T1 partial: ``partial_at_t1_fraction`` (default 33%; was hardcoded 50%)
- initial_stop and initial_risk are immutable after confirmation
- Gap-down slippage (exit at Open if Open < stop) — unchanged
- PENDING state → confirm at next-day Open with gap filter — unchanged
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Dict, List, Tuple, Optional
from datetime import datetime, timedelta, date

from zoneinfo import ZoneInfo

from .storage import PaperTradeStorage, is_trend_hold

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

# NYSE timezone & market hours
_NYSE_TZ = ZoneInfo("America/New_York")
NYSE_OPEN_TIME = "09:30"  # NYSE opens 09:30 ET (= 16:30 Turkey time in winter)

# V4 Constants
# GAP LİMİTLERİ — 2026-07-17'de ölçüldü (scripts/measure_gap_filter.py,
# Variant B örneklemi n=408, giriş t+1 open, 2024-06→2026-05):
#   Eski ±5 kuralı ölçülen R10 edge'i +2.42% → +1.86%'ya düşürüyordu.
#   Reddedilen gap-down'lar (n=8) R10 edge +25.97% ile EN İYİ gruptu
#   ("shakeout" girişleri); gap-up reddi de pozitifti (+3.89, n=17, zayıf).
#   Up-cap'in maliyeti ~0 (up5/dn-yok: +2.35 t=2.67 ≈ filtresiz +2.42 t=2.75)
#   ve pump-open/exhaustion koruması olarak kalıyor.
# Karar: up 5% KALDI, down 5% → 7% GEVŞETİLDİ
#   (ölçülen hücre up5/dn7: n=387, R10 edge +2.24, t=2.56).
# Bu değerleri scripts/measure_gap_filter.py'yi yeniden koşmadan DEĞİŞTİRME.
#
# 2026-08-04: değerler ayardan OKUNUYOR (eskiden kod sabitiydi). Tuzak şuydu —
# settings JSON'da max_gap_down_pct=4.0 yazıyordu ama kod 7.0 sabitini
# kullanıyordu; ayarı değiştiren biri davranışın değişmediğini fark etmiyordu
# ("ölü ayar"). Artık tek kaynak: settings. Fallback yalnız ayar okunamazsa.
def _gap_limits() -> Tuple[float, float]:
    try:
        from swing_trader.small_cap.settings_config import load_settings

        s = load_settings()
        return float(s.max_gap_up_pct), float(s.max_gap_down_pct)
    except Exception:
        logger.warning("Gap limitleri ayardan okunamadı — ölçülen varsayılan (5/7) kullanılıyor")
        return 5.0, 7.0


# 2026-08-05: EskiDEN burada `MAX_GAP_UP_PCT, MAX_GAP_DOWN_PCT = _gap_limits()`
# vardı — yani limitler MODÜL İMPORT ANINDA donuyordu. Sonuç, 2026-08-04'te
# kapatılan tuzağın yarısının geri gelmesiydi: kullanıcı UI'dan gap limitini
# değiştiriyor, ayar DB'ye yazılıyor, ama çalışan süreç import anındaki değeri
# kullanmaya devam ediyordu (yeniden başlatmaya kadar hiçbir şey olmuyordu).
# Artık her kontrolde ayardan okunuyor; load_settings 30 sn önbellekli olduğu
# için maliyeti yok.


# T1 KISMİ ORANI — 2026-08-04'te ölçüldü (scripts/measure_t1_fraction.py,
# 78 Q80+ sinyal, gerçek motor + gerçek exit + slippage):
#     %25  EV +3.31%   (TRAIN +2.59  OOS +3.81)
#     %33  EV +3.11%   (TRAIN +2.35  OOS +3.63)   ← seçilen
#     %50  EV +2.69%   (TRAIN +1.86  OOS +3.26)   ← eski canlı değer
#     %66  EV +2.29%   |   %100 EV +1.44%
# İlişki MONOTONİK ve TRAIN/OOS'ta aynı yönde: az satmak daha iyi. Sebep
# mekanik — swing getiri dağılımı sağa çarpık, T1'de çok satmak sağ kuyruğu
# (büyük kazananları) kesiyor. Breakeven-stop koruması oranı ne olursa olsun
# T1'de devreye girdiği için düşük oran güvenliği azaltmıyor.
#
# %25 en yüksek EV'yi verdi ama ölçülen aralığın SINIRINDA — monotonik bir
# eğrinin uç noktasını seçmek klasik aşırı-uydurma tuzağıdır (20% veya 15%
# daha mı iyi? ölçülmedi). %33 iç noktada, kazancın %87'sini yakalıyor
# (0.42 puanın 0.35'i) ve tüm diğer ölçümlerimizin kullandığı değer —
# ölçüm yığını kendi içinde tutarlı kalıyor.
#
# NOT: bu değer eskiden koda gömülüydü (%50) ve settings'teki
# partial_at_t1_fraction canlıda HİÇ okunmuyordu ("ölü ayar" + parite kırığı:
# harness %33 ölçüyor, canlı %50 uyguluyordu). Artık tek kaynak settings.
def _t1_partial_fraction() -> float:
    try:
        from swing_trader.small_cap.settings_config import load_settings

        return float(load_settings().partial_at_t1_fraction)
    except Exception:
        logger.warning("T1 kısmi oranı ayardan okunamadı — ölçülen varsayılan (0.33)")
        return 0.33

# 2026-07-26: 1.5 → 2.5. Exit ölçümü (scripts/exit_lab_vce_rvol.py, 57 ticker
# 2024-06→2026-05, VCE n=387 + RVOL thrust n=330) canlı tracker mantığıyla
# (chandelier trail peak-3ATR, T1 kısmi+BE) doğrulandı: confirm stop'u 1.5→2.5
# ATR genişletmek VCE EV'yi +1.97→+2.64%, RVOL EV'yi +0.30→+0.97% yükseltiyor
# ve WR'yi %49→%60'a çıkarıyor. Dar stop iyi trade'leri gürültüde stop'luyordu.
CONFIRM_ATR_MULTIPLIER = 2.5   # Stop distance at confirmation (ölçümle: geniş stop kazanıyor)
CONFIRM_TARGET_R = 2.0         # Target = entry + R × this (was 3.0 — too greedy)

# 2026-07-26: cap'ler genişletildi (%8-12 → %14-18). Aynı ölçüm: stop 2.5x ATR
# hesaplansa bile eski dar cap'ler onu %8-10'a kırpıp "geniş stop" kazanımını
# yok ediyordu. cap%15 bandı EV/WR artışının çoğunu yakalar, stop3.0/cap%20'nin
# geniş kuyruk riskinden (%5 en kötü −19~−22) kaçınır. Chandelier trail zaten
# kârı kilitliyor; bu cap yalnız BAŞLANGIÇ stop'un ne kadar nefes alacağını belirler.
# Type S (squeeze) 2026-08-04'te kaldırıldı — girdisi (short-interest) geçmişe
# dönük yok, hiç doğrulanamamıştı; katalizör modülü silinince oluşamaz hale geldi.
MAX_STOP_BY_TYPE = {
    'C': 0.14,   # Early entry — lower volatility expected
    'A': 0.15,   # Continuation
    'B': 0.16,   # Momentum
}
MAX_STOP_DEFAULT = 0.15

def gap_percent(open_price: float, signal_price: float) -> float:
    """Sinyal kapanışına göre t+1 açılış gap'i (%). Canlı onay ve backtest ortak."""
    return ((open_price / signal_price) - 1) * 100


def confirm_entry_levels(open_price: float, signal_price: float, atr: float, swing_type: str,
                         stop_loss: float, target: float, target_2: float) -> Tuple[float, float, float]:
    """PENDING → OPEN seviye matematiği (tek kaynak: canlı tracker + backtest).

    Stop = açılış − 2.5×ATR, tipe özgü tavanla sınırlı (en fazla %14–16 aşağı).
    T1 = sinyalin hedef yüzdesi açılışa ölçeklenir, en az 1R. T2 orantılı ölçeklenir.
    ATR yoksa sinyalin stop/hedef yüzdeleri açılışa taşınır.
    """
    orig_stop_pct = (signal_price - stop_loss) / signal_price if signal_price > 0 else 0.08
    orig_target_pct = (target - signal_price) / signal_price if signal_price > 0 else 0.15
    if atr > 0:
        new_stop = round(open_price - (atr * CONFIRM_ATR_MULTIPLIER), 2)
        max_stop_pct = MAX_STOP_BY_TYPE.get(swing_type, MAX_STOP_DEFAULT)
        max_stop = open_price * (1 - max_stop_pct)
        if new_stop < max_stop:
            new_stop = round(max_stop, 2)
        # Sinyalin T1 yüzdesi zaten tipe özgü ATR tavanlarını uyguladı; 2R gibi
        # şişirilmiş bir hedef T1 kısmisini hiç tetiklemezdi.
        new_target = round(open_price * (1 + orig_target_pct), 2)
        min_target = round(open_price + (open_price - new_stop), 2)   # en az 1R
        if new_target < min_target:
            new_target = min_target
    else:
        new_stop = round(open_price * (1 - orig_stop_pct), 2)
        new_target = round(open_price * (1 + orig_target_pct), 2)
    orig_t2 = target_2 or target
    if signal_price > 0 and orig_t2 > 0:
        new_t2 = round(open_price * (1 + (orig_t2 / signal_price) - 1), 2)
    else:
        new_t2 = new_target
    return new_stop, new_target, new_t2


# PENDING: if still unresolved after this many calendar days, auto-REJECT (data gaps / user never opened UI)
GRW_HISTORY_DAYS = 120          # 50 seanslık ortalama için girişten önce çekilen takvim günü
MAX_STALE_PENDING_CALENDAR_DAYS = 14


def _exit_ts(exit_date, hour: int, minute: int) -> str:
    """Convert date + NYSE-local hour:minute → UTC ISO-8601 string."""
    from datetime import timezone as _utctz
    if isinstance(exit_date, str):
        exit_date = datetime.strptime(exit_date[:10], '%Y-%m-%d').date()
    dt_nyse = datetime(exit_date.year, exit_date.month, exit_date.day,
                       hour, minute, 0, tzinfo=_NYSE_TZ)
    return dt_nyse.astimezone(_utctz.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


class PaperTradeTracker:
    """
    Track paper trades and detect exits.
    
    V3 Exit Types:
    - STOPPED: Price hit stop loss (with gap-down slippage)
    - TRAILED: Trailing stop triggered (profit protection)
    - TARGET: Price hit target
    - TIMEOUT: Max hold days exceeded
    - MANUAL: User manually closed
    - REJECTED: PENDING trade failed gap filter
    
    Akış (güncel):
    - Yeni sinyal PENDING olarak açılır
    - Ertesi gün: Open fiyatında onay + gap filtresi (ayardan: +5% / −7%)
    - Chandelier trailing: giriş sonrası GÖRÜLEN EN YÜKSEK tepe − 3 ATR,
      +1.5 ATR kâra ulaşıldıktan sonra devreye girer (monoton, yalnız yukarı)
    - T1'de ayardan okunan oran kadar kısmi satış + stop başabaşa çekilir
    - Stop, trail GÜNCELLEMESİNDEN ÖNCE kontrol edilir (aynı-bar sıralaması)
    - Trail her koşuda baştan hesaplanır (persist edilen trailing_stop girdi DEĞİL —
      KYMR 2026-08-14: persist edilen trail geçmiş bara uygulanınca sahte TRAILED)
    - Stop'un altında açılış → Open fiyatından çıkış (gerçekçi kayma)
    - Timeout işlem günü sayar (takvim günü DEĞİL)
    """
    
    def __init__(self, storage: PaperTradeStorage = None):
        """Initialize tracker with storage."""
        self.storage = storage or PaperTradeStorage()
    
    def fetch_price_history(
        self, 
        ticker: str, 
        start_date: str, 
        end_date: str = None,
        auto_adjust: bool = True,
    ) -> Optional[pd.DataFrame]:
        """
        Fetch price history for a ticker.
        
        Args:
            ticker: Stock ticker
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD), defaults to today
        
        Returns:
            DataFrame with OHLCV data
        """
        import pandas as pd
        import yfinance as yf

        try:
            stock = yf.Ticker(ticker)

            # yfinance 'end' is EXCLUSIVE — add 2 days to cover weekends/holidays
            if end_date is None:
                end_dt = datetime.now() + timedelta(days=2)
            else:
                end_dt = datetime.strptime(end_date[:10], '%Y-%m-%d') + timedelta(days=2)

            end_date_adj = end_dt.strftime('%Y-%m-%d')

            # auto_adjust=False (GRW): temettüye göre geriye dönük düzeltme YOK. Aylarca tutulan pozisyonda
            # düzeltilmiş fiyat her temettüde eski barları değiştirir → işlenmiş barların parmak izi bozulur.
            df = stock.history(start=start_date, end=end_date_adj, auto_adjust=auto_adjust)

            # Fallback: if start/end approach returns empty, use period
            if df is None or len(df) == 0:
                logger.warning(f"No data with start/end for {ticker}, trying period='1mo'")
                df = stock.history(period='1mo', auto_adjust=auto_adjust)

            if df is not None and len(df) > 0:
                df = df.reset_index()
                df['Date'] = pd.to_datetime(df['Date']).dt.date
                # yfinance ara sıra Volume dolu / OHLC NaN bar döndürüyor
                # (data/fetcher.py _drop_incomplete_last_bar aynı arızayı tarama
                # tarafında eliyor). Bu yol ayrı olduğu için NaN buradan sızıp
                # current_price/unrealized_pnl olarak DB'ye yazılıyor, ardından
                # GET /api/trades ve /api/performance JSON serileştirmede 500
                # veriyordu (2026-08-02: id=72 HR, id=76 DNOW).
                _ohlc = [c for c in ('Open', 'High', 'Low', 'Close') if c in df.columns]
                if _ohlc:
                    df = df.dropna(subset=_ohlc)
                if len(df) == 0:
                    logger.warning(f"{ticker}: tüm barlar NaN OHLC — fiyat geçmişi yok sayıldı")
                    return None
                # Bugünün henüz kapanmamış barını kullanma. KYMR'de (ve genel
                # olarak) tamamlanmamış son barın High'ı trail'i şişirir; seans
                # bitince Low o trail'i geriye dönük etiketleyebilir. Tarama
                # yolu (_drop_incomplete_last_bar) zaten aynı kuralı uyguluyor.
                today_ny = datetime.now(tz=_NYSE_TZ).date()
                last_d = df['Date'].iloc[-1]
                if hasattr(last_d, 'date'):
                    last_d = last_d.date()
                if last_d == today_ny:
                    now_ny = datetime.now(tz=_NYSE_TZ)
                    session_done = now_ny.hour > 16 or (now_ny.hour == 16 and now_ny.minute >= 10)
                    if not session_done and len(df) > 1:
                        df = df.iloc[:-1].copy()
                return df

        except Exception as e:
            logger.error(f"Error fetching price history for {ticker}: {e}")

        # yfinance failed — try Tiingo (tracks open trades; needs real price data)
        tiingo_key = self._get_tiingo_key()
        if tiingo_key:
            try:
                import requests as _req
                end_for_tiingo = end_date or (datetime.now() + timedelta(days=1)).strftime('%Y-%m-%d')
                resp = _req.get(
                    f'https://api.tiingo.com/tiingo/daily/{ticker}/prices',
                    params={
                        'startDate': start_date,
                        'endDate': end_for_tiingo,
                        'token': tiingo_key,
                        'columns': 'date,open,high,low,close,volume',
                    },
                    timeout=15,
                )
                if resp.status_code == 200:
                    raw = resp.json()
                    if raw:
                        df = pd.DataFrame(raw)
                        df.rename(columns={'date': 'Date', 'open': 'Open', 'high': 'High',
                                           'low': 'Low', 'close': 'Close', 'volume': 'Volume'}, inplace=True)
                        df['Date'] = pd.to_datetime(df['Date']).dt.tz_convert(None).dt.date
                        logger.info(f"[Tiingo] Price history for {ticker}: {len(df)} rows")
                        return df
            except Exception as te:
                logger.warning(f"Tiingo price history failed for {ticker}: {te}")

        logger.warning(f"No price data for {ticker} (yfinance and Tiingo both failed)")
        return None

    def _get_tiingo_key(self) -> str:
        """Read Tiingo API key from config.yaml (no circular import)."""
        try:
            import yaml
            from pathlib import Path
            config_path = Path(__file__).parent.parent.parent / 'config.yaml'
            with open(config_path, encoding='utf-8') as f:
                cfg = yaml.safe_load(f) or {}
            return cfg.get('api_keys', {}).get('tiingo', '')
        except Exception:
            return ''
    
    def check_exit_conditions(self, trade: Dict, price_history) -> Tuple[str, float, str, str, float]:
        """Compatibility facade over the pure chronological daily-bar evaluator."""
        from .execution import evaluate
        return evaluate(trade, price_history, _t1_partial_fraction())[1]
    
    def get_current_price(self, ticker: str) -> Optional[float]:
        """Get current/last price for a ticker. Uses period='5d' to handle weekends."""
        import yfinance as yf

        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period='5d')
            if hist is not None and len(hist) > 0:
                return round(float(hist['Close'].iloc[-1]), 4)
            return None
        except Exception as e:
            logger.error(f"Error getting current price for {ticker}: {e}")
            return None
    
    def update_trade_status(self, trade: Dict, user_id: Optional[str] = None) -> Dict:
        """Commit checkpoint, partial leg and terminal PnL in one CAS transaction."""
        from .execution import evaluate
        # Do not trust a caller's stale copy; never replay or overwrite closed rows.
        fresh = self.storage.get_trade_by_id(trade['id'], user_id)
        if fresh is None:
            return trade
        trade = fresh
        if trade.get('status') != 'OPEN':
            return trade
        today = datetime.now(tz=_NYSE_TZ).strftime('%Y-%m-%d')
        start = trade['entry_date'][:10]
        grw = is_trend_hold(trade)
        if grw:      # çıkış kuralı 50 günlük ortalamaya bakar → girişten önceki barlar da gerekir
            start = (datetime.strptime(start, '%Y-%m-%d') - timedelta(days=GRW_HISTORY_DAYS)).strftime('%Y-%m-%d')
        history = self.fetch_price_history(trade['ticker'], start, today, auto_adjust=not grw)
        if history is None or len(history) == 0:
            trade['execution_warning'] = 'REVIEW_REQUIRED: PRICE_HISTORY_UNAVAILABLE'
            # No fabricated exits, marks or checkpoint advance on missing data.
            return trade
        # Provider fallbacks must obey the same completed-session cutoff.
        from ..utils.market_calendar import last_completed_session
        import pandas as pd
        history = history[pd.to_datetime(history['Date']).dt.date <= last_completed_session()]
        updates, result = evaluate(trade, history, _t1_partial_fraction())
        if not updates:
            trade['execution_warning'] = result[3]
            return trade
        if self.storage.apply_execution_updates(trade, updates, user_id):
            trade.update(updates)
        else:
            trade = self.storage.get_trade_by_id(trade['id'], user_id) or trade
            trade['execution_warning'] = 'CONCURRENT_UPDATE: no duplicate execution committed'
        return trade
    
    def update_all_open_trades(self, user_id: Optional[str] = None) -> List[Dict]:
        """
        Update all open trades.
        
        Returns:
            List of updated trade dicts
        """
        open_trades = self.storage.get_open_trades(user_id)
        updated_trades = []
        
        for trade in open_trades:
            updated = self.update_trade_status(trade, user_id)
            updated_trades.append(updated)
        
        return updated_trades
    
    def add_trade_from_signal(self, signal: Dict, user_id: Optional[str] = None) -> int:
        """
        Add a paper trade from a SmallCap signal.
        
        V3: Saves as PENDING status. Entry will be confirmed at next-day Open
        when user clicks 'Update Prices' (with gap filter applied).
        
        Args:
            signal: Signal dict from SmallCapEngine
            user_id: Supabase auth user id when logged in (RLS / per-user duplicates)
        
        Returns:
            Trade ID
        """
        signal_price = signal['entry_price']  # Today's close

        # ── ENTRY-WINDOW GUARD (ölçüm disiplini) ─────────────────────────
        # VCE edge'i, sinyal barının ERTESİ seans açılışından (t+1 open)
        # ölçüldü. O açılış geçtiyse (ör. seans içi taramada dünkü bara ait
        # sinyal, ya da bayat bir listeden geç tıklama) giriş artık ölçülen
        # pattern değildir (t+2 = ölçülmemiş) — trade AÇILMAZ.
        from ..utils.market_calendar import entry_window_open
        signal_date_str = signal.get('date') or datetime.now(tz=_NYSE_TZ).strftime('%Y-%m-%d')
        try:
            _bar_d = datetime.strptime(signal_date_str[:10], '%Y-%m-%d').date()
            if not entry_window_open(_bar_d):
                logger.warning(
                    f"{signal['ticker']}: entry window missed (signal bar {_bar_d}, "
                    f"next open already passed) — trade NOT created"
                )
                return -3
        except ValueError:
            pass  # tarih parse edilemezse eski davranış (bugün varsay)

        strategy = str(signal.get('strategy') or 'LEGACY').upper()
        if strategy == 'H6S':
            return self._add_h6s_trade(signal, signal_price, signal_date_str, user_id)
        if is_trend_hold(strategy):
            return self._add_grw_trade(signal, signal_price, signal_date_str, user_id, strategy=strategy)

        # Calculate ATR for trailing stop
        atr = 0
        try:
            from ..small_cap.risk import SmallCapRisk
            import yfinance as yf

            risk = SmallCapRisk()
            ticker = signal['ticker']
            stock = yf.Ticker(ticker)
            hist = stock.history(period='3mo')
            if hist is not None and len(hist) >= 14:
                hist = hist.reset_index()
                hist.columns = [c if c != 'Date' else 'Date' for c in hist.columns]
                atr = risk.calculate_atr(hist)
        except Exception as e:
            logger.warning(f"Could not calculate ATR for {signal['ticker']}: {e}")
        
        # Compute expected confirmation date = next NYSE SESSION after signal_date.
        # Holiday-aware (skips weekends AND market holidays like Juneteenth) so we
        # never tell the user a signal confirms on a closed session.
        # (signal_date_str yukarıda entry-window guard'ında hesaplandı)
        from ..utils.market_calendar import next_trading_day
        signal_dt = datetime.strptime(signal_date_str[:10], '%Y-%m-%d')
        confirm_dt = next_trading_day(signal_dt.date())
        confirm_date_str = confirm_dt.strftime('%d %B %Y')  # e.g. "22 June 2026"

        trade = {
            'ticker': signal['ticker'],
            'entry_date': signal_date_str + ' ' + datetime.now(tz=_NYSE_TZ).strftime('%H:%M'),
            'entry_price': signal_price,  # Will be updated at confirmation
            'stop_loss': signal['stop_loss'],
            'target': signal['target_1'],
            'target_2': signal.get('target_2', signal['target_1']),
            'swing_type': signal.get('swing_type', 'A'),
            'quality_score': signal.get('quality_score', 0),
            'position_size': signal.get('position_size', 100),
            'max_hold_days': signal.get('hold_days_max', 7),
            'notes': (
                f"PENDING — {confirm_date_str} açılışında onaylanacak. "
                f"Sinyal fiyatı: ${signal_price:.2f} | "
                f"Gap filtresi: -{_gap_limits()[1]}% / +{_gap_limits()[0]}%"
            ),
            'trailing_stop': signal['stop_loss'],
            'initial_stop': signal['stop_loss'],
            'atr': round(atr, 4) if atr else 0,
            'signal_price': signal_price,
            'status': 'PENDING',
            'strategy': 'LEGACY',
        }

        # Block if ticker already has an active PENDING or OPEN trade.
        # NOTE: old check used date-only string vs stored datetime — always missed. Fixed in storage.
        if self.storage.check_duplicate(trade['ticker'], user_id=user_id, strategy='LEGACY'):
            logger.warning(
                f"Duplicate blocked: {trade['ticker']} already has an active PENDING/OPEN trade"
            )
            return -1

        # Cooldown: block re-entry within N days of a recently CLOSED trade.
        # Clock starts from exit_date (not entry_date) so a 5-day hold doesn't
        # eat the entire cooldown window before we even get out.
        try:
            from ..small_cap.settings_config import load_settings
            cooldown_days = load_settings().cooldown_days
        except Exception:
            cooldown_days = 5
        if cooldown_days > 0 and self.storage.check_cooldown_active(
            trade['ticker'], cooldown_days, user_id, strategy='LEGACY'
        ):
            logger.warning(
                f"Cooldown active for {trade['ticker']}: closed within last {cooldown_days} days"
            )
            return -2

        return self.storage.add_trade(trade, user_id)
    
    def _add_h6s_trade(self, signal: Dict, signal_price: float, signal_date_str: str,
                       user_id: Optional[str]) -> int:
        """H6S (Lab v3 Ek J2) PENDING kaydı: ATR sinyal günü ATR14'ü (gölge/lab tanımı), hedef yok,
        8 seans, cooldown yok (lab: yalnız hisse başına tek pozisyon), tekrar kontrolü H6S içinde."""
        from ..shadow.rules import PARAMS_H6S
        atr = float(signal.get('atr14') or 0)
        if atr <= 0:
            logger.warning("%s: H6S signal without ATR14 — not created", signal['ticker'])
            return 0
        if self.storage.check_duplicate(signal['ticker'], user_id=user_id, strategy='H6S'):
            return -1
        stop = round(signal_price - PARAMS_H6S['stop_atr'] * atr, 2)
        trade = {
            'ticker': signal['ticker'],
            'entry_date': signal_date_str[:10] + ' ' + datetime.now(tz=_NYSE_TZ).strftime('%H:%M'),
            'entry_price': signal_price, 'signal_price': signal_price,
            'stop_loss': stop, 'initial_stop': stop, 'trailing_stop': stop,
            'target': 0.0, 'target_2': 0.0,                  # H6S: hedef yok
            'swing_type': 'A', 'quality_score': 0,
            'position_size': int(signal.get('position_size') or 0),
            'max_hold_days': int(PARAMS_H6S['hold_sessions']),
            'atr': round(atr, 4), 'status': 'PENDING', 'strategy': 'H6S',
            'notes': (f"H6S PENDING — ertesi açılışta girilir (gap filtresi yok). Stop açılış − "
                      f"{PARAMS_H6S['stop_atr']}×ATR, {PARAMS_H6S['hold_sessions']}. seans kapanışında çıkış, "
                      f"hedef/trail yok. Küçük hisse rejimi: {signal.get('regime', '?')}"),
        }
        return self.storage.add_trade(trade, user_id)

    def _add_grw_trade(self, signal: Dict, signal_price: float, signal_date_str: str,
                       user_id: Optional[str], strategy: str = 'GRW') -> int:
        """GRW (Lab v3 Ek W) PENDING kaydı: hedef ve süre sınırı yok; stop açılışta kesinleşir.
        ``strategy`` = 'THR' ise aynı kayıt sıçrama hesabına yazılır (Ek AG; motor aynı).

        PENDING iken ``initial_stop`` = kırılım gününün dibi (stopun tabanı; açılış bunun altındaysa işlem
        yok), ``stop_loss`` = sinyal kapanışına göre tahmin. Açılış onayında ikisi de kesin stop olur.
        """
        from ..shadow.rules import PARAMS_GRW
        low = float(signal.get('signal_low') or 0)
        if not 0 < low < signal_price:
            logger.warning("%s: %s signal without a usable signal-day low — not created", signal['ticker'], strategy)
            return 0
        if self.storage.check_duplicate(signal['ticker'], user_id=user_id, strategy=strategy):
            return -1
        est = round(max(low, (1 - PARAMS_GRW['max_stop']) * signal_price), 2)
        trade = {
            'ticker': signal['ticker'],
            'entry_date': signal_date_str[:10] + ' ' + datetime.now(tz=_NYSE_TZ).strftime('%H:%M'),
            'entry_price': signal_price, 'signal_price': signal_price,
            'stop_loss': est, 'initial_stop': round(low, 4), 'trailing_stop': est,
            'target': 0.0, 'target_2': 0.0,                  # GRW: hedef yok
            'swing_type': 'A', 'quality_score': 0,
            'position_size': int(signal.get('position_size') or 0),
            'max_hold_days': 0,                              # süre sınırı yok
            'atr': 0.0, 'status': 'PENDING', 'strategy': strategy,
            'notes': (f"{strategy} PENDING — ertesi açılışta girilir. Açılış ${low:.2f} ya da altındaysa işlem yok. "
                      f"Stop = max(${low:.2f}, açılış − %{PARAMS_GRW['max_stop'] * 100:.0f}); kapanış "
                      f"{PARAMS_GRW['sma']} günlük ortalamanın altına inince ertesi açılışta satış. "
                      f"SPY rejimi: {signal.get('regime', '?')}"),
        }
        return self.storage.add_trade(trade, user_id)

    def confirm_pending_trades(self, user_id: Optional[str] = None) -> List[Dict]:
        """
        Confirm PENDING trades at next-day Open price.
        
        V3 Logic:
        1. Fetch next trading day's Open price
        2. Apply gap filter (>5% up or >3% down = REJECT)
        3. Recalculate stop/target based on actual Open entry
        4. Change status to OPEN
        
        Returns:
            List of confirmed/rejected trade dicts
        """
        results = []
        open_trades = self.storage.get_open_trades(user_id)  # Includes PENDING
        pending = [t for t in open_trades if t.get('status') == 'PENDING']

        _now_nyse = datetime.now(tz=_NYSE_TZ)
        today_str = _now_nyse.strftime('%Y-%m-%d')
        today_d = _now_nyse.date()
        for trade in pending:
            ticker = trade['ticker']
            signal_price = trade.get('signal_price') or trade['entry_price']
            signal_date = trade['entry_date'][:10]  # sadece YYYY-MM-DD kısmı
            trade_id = trade['id']
            
            # Fetch price data: extend end through "today" so long-idle pending rows still resolve
            try:
                start_dt = datetime.strptime(signal_date, '%Y-%m-%d')
                signal_dt = start_dt.date()
                pending_age_days = (today_d - signal_dt).days
                stale = pending_age_days > MAX_STALE_PENDING_CALENDAR_DAYS

                fetch_start = (signal_dt - timedelta(days=10)).strftime('%Y-%m-%d')
                end_cap = max(signal_dt + timedelta(days=15), today_d)
                fetch_end = end_cap.strftime('%Y-%m-%d')
                price_data = self.fetch_price_history(
                    ticker, fetch_start, fetch_end,
                    auto_adjust=not is_trend_hold(trade))
                
                if price_data is None or len(price_data) == 0:
                    if stale:
                        exit_d = today_str
                        self.storage.close_trade(
                            trade_id, signal_price, exit_d, 'REJECTED',
                            "REJECTED: Pending expired — no market data after extended wait",
                            user_id,
                        )
                        trade['confirm_status'] = 'expired'
                        trade['reject_reason'] = "No market data (stale pending)"
                        results.append(trade)
                        logger.warning(
                            f"[{ticker}] PENDING → REJECTED (stale, no yfinance data) signal_date={signal_date}"
                        )
                    else:
                        logger.warning(
                            f"[{ticker}] PENDING kalıyor: yfinance veri döndürmedi "
                            f"(signal_date={signal_date})"
                        )
                        trade['confirm_status'] = 'waiting'
                        results.append(trade)
                    continue
                
                # Find first trading day AFTER signal_date (next-day Open)
                next_days = price_data[price_data['Date'] > signal_dt]
                
                if len(next_days) == 0:
                    if stale:
                        self.storage.close_trade(
                            trade_id, signal_price, today_str, 'REJECTED',
                            "REJECTED: Pending expired — no session after signal date",
                            user_id,
                        )
                        trade['confirm_status'] = 'expired'
                        trade['reject_reason'] = "No trading day after signal (stale)"
                        results.append(trade)
                        logger.warning(
                            f"[{ticker}] PENDING → REJECTED (stale, no next session) signal_date={signal_date}"
                        )
                    else:
                        logger.info(
                            f"[{ticker}] PENDING kalıyor: signal_date={signal_date} sonrası henüz işlem günü yok "
                            f"(bugün son veri: {today_str})"
                        )
                        trade['confirm_status'] = 'waiting'
                        results.append(trade)
                    continue
                
                next_day = next_days.iloc[0]
                open_price = float(next_day['Open'])
                # Build proper UTC timestamp for NYSE open (09:30 ET → UTC)
                _nd_str = str(next_day['Date']).split(' ')[0]  # "YYYY-MM-DD"
                _nd_obj = datetime.strptime(_nd_str, '%Y-%m-%d')
                _nyse_open = datetime(_nd_obj.year, _nd_obj.month, _nd_obj.day,
                                      9, 30, 0, tzinfo=_NYSE_TZ)
                from datetime import timezone as _utctz
                entry_date = _nyse_open.astimezone(_utctz.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
                
                gap_pct = gap_percent(open_price, signal_price)
                if str(trade.get('strategy') or '').upper() == 'H6S':
                    from ..shadow.rules import PARAMS_H6S
                    atr_v = float(trade.get('atr') or 0)
                    stop_loss = round(open_price - PARAMS_H6S['stop_atr'] * atr_v, 2)
                    ok = self.storage.update_trade(trade_id, {
                        'status': 'OPEN', 'entry_price': round(open_price, 2), 'entry_date': entry_date,
                        'stop_loss': stop_loss, 'initial_stop': stop_loss, 'trailing_stop': stop_loss,
                        'initial_risk': round((round(open_price, 2) - stop_loss) * trade['position_size'], 8),
                        'notes': (f"H6S: açılış ${open_price:.2f} (gap {gap_pct:+.1f}%, filtre yok), stop "
                                  f"${stop_loss:.2f} ({PARAMS_H6S['stop_atr']}×ATR), "
                                  f"{PARAMS_H6S['hold_sessions']}. seans kapanışında çıkış"),
                    }, user_id)
                    trade['confirm_status'] = 'confirmed' if ok else 'concurrent_update'
                    trade['entry_price'], trade['gap_pct'] = open_price, gap_pct
                    results.append(trade)
                    continue

                if is_trend_hold(trade):
                    from ..shadow.rules import PARAMS_GRW
                    low = float(trade.get('initial_stop') or 0)          # PENDING: kırılım gününün dibi
                    entry_px = round(open_price, 2)
                    stop_loss = round(max(low, (1 - PARAMS_GRW['max_stop']) * open_price), 2)
                    if low <= 0 or open_price <= low or stop_loss >= entry_px:
                        self.storage.close_trade(
                            trade_id, signal_price, entry_date, 'REJECTED',
                            f"REJECTED: GRW — açılış ${open_price:.2f}, kırılım gününün dibi ${low:.2f} "
                            f"(açılış dibin üstünde değil; işlem yok)", user_id)
                        trade['confirm_status'] = 'rejected'
                        trade['reject_reason'] = 'GAP_BELOW_STOP'
                        results.append(trade)
                        continue
                    ok = self.storage.update_trade(trade_id, {
                        'status': 'OPEN', 'entry_price': entry_px, 'entry_date': entry_date,
                        'stop_loss': stop_loss, 'initial_stop': stop_loss, 'trailing_stop': stop_loss,
                        'initial_risk': round((entry_px - stop_loss) * trade['position_size'], 8),
                        'notes': (f"GRW: açılış ${open_price:.2f} (gap {gap_pct:+.1f}%), stop ${stop_loss:.2f} "
                                  f"(kırılım gününün dibi, en çok %{PARAMS_GRW['max_stop'] * 100:.0f}); kapanış "
                                  f"{PARAMS_GRW['sma']} günlük ortalamanın altına inince ertesi açılışta satış"),
                    }, user_id)
                    trade['confirm_status'] = 'confirmed' if ok else 'concurrent_update'
                    trade['entry_price'], trade['gap_pct'] = open_price, gap_pct
                    results.append(trade)
                    continue

                # Gap filter — limitler her kontrolde ayardan okunur
                max_gap_up, max_gap_down = _gap_limits()

                if gap_pct > max_gap_up:
                    # Gap-up too big — momentum exhausted, reject
                    self.storage.close_trade(
                        trade_id, signal_price, entry_date, 'REJECTED',
                        f"REJECTED: Gap-up {gap_pct:+.1f}% > {max_gap_up}% limit",
                        user_id
                    )
                    trade['confirm_status'] = 'rejected'
                    trade['reject_reason'] = f"Gap-up {gap_pct:+.1f}%"
                    results.append(trade)
                    continue
                
                if gap_pct < -max_gap_down:
                    # Gap-down too big — bad news, reject
                    self.storage.close_trade(
                        trade_id, signal_price, entry_date, 'REJECTED',
                        f"REJECTED: Gap-down {gap_pct:+.1f}% > {max_gap_down}% limit",
                        user_id
                    )
                    trade['confirm_status'] = 'rejected'
                    trade['reject_reason'] = f"Gap-down {gap_pct:+.1f}%"
                    results.append(trade)
                    continue
                
                # Recalculate stop/target based on actual entry (Open)
                stop_loss, target, target_2 = confirm_entry_levels(
                    open_price, signal_price, trade.get('atr') or 0, trade.get('swing_type', 'A'),
                    trade['stop_loss'], trade['target'], trade.get('target_2') or trade['target'],
                )

                # Confirm the trade
                confirmed = self.storage.update_trade(trade_id, {
                    'status': 'OPEN',
                    'entry_price': round(open_price, 2),
                    'entry_date': entry_date,
                    'stop_loss': stop_loss,
                    'initial_stop': stop_loss,
                    'initial_risk': round((round(open_price, 2) - stop_loss) * trade['position_size'], 8),
                    'trailing_stop': stop_loss,
                    'target': target,
                    'target_2': target_2,
                    'notes': f"Confirmed at Open ${open_price:.2f} (gap {gap_pct:+.1f}%)"
                }, user_id)
                if not confirmed:
                    trade['confirm_status'] = 'concurrent_update'
                    results.append(trade)
                    continue
                
                trade['confirm_status'] = 'confirmed'
                trade['entry_price'] = open_price
                trade['gap_pct'] = gap_pct
                results.append(trade)
                
                logger.info(
                    f"Confirmed {ticker}: Open ${open_price:.2f} "
                    f"(gap {gap_pct:+.1f}%), stop ${stop_loss:.2f}, target ${target:.2f}"
                )
                
            except Exception as e:
                logger.error(f"Error confirming {ticker}: {e}")
                trade['confirm_status'] = 'error'
                results.append(trade)
        
        return results
    
    def manual_close_trade(
        self, 
        trade_id: int, 
        exit_price: float = None,
        notes: str = "Manually closed",
        user_id: Optional[str] = None,
    ) -> bool:
        """
        Manually close a trade.
        
        If exit_price is None, uses current price.
        """
        trade = self.storage.get_trade_by_id(trade_id, user_id)
        if not trade:
            return False
        
        if exit_price is None:
            exit_price = self.get_current_price(trade['ticker'])
            if exit_price is None:
                exit_price = trade['entry_price']
        
        from datetime import timezone as _utctz
        exit_date = datetime.now(tz=_utctz.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

        return self.storage.close_trade(
            trade_id, exit_price, exit_date, 'MANUAL', notes, user_id
        )
