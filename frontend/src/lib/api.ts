import axios, { AxiosError, InternalAxiosRequestConfig } from "axios";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export const api = axios.create({
    baseURL: API_BASE,
    timeout: 120000, // 2 min for scan operations
});

const FLY_WAKE_RETRIES = 3;
const FLY_WAKE_STATUSES = new Set([502, 503, 504]);

type RetryConfig = InternalAxiosRequestConfig & { _retryCount?: number };

function isFlyWakeFailure(err: AxiosError): boolean {
    const status = err.response?.status;
    if (status && FLY_WAKE_STATUSES.has(status)) return true;
    // Fly 502 often surfaces as CORS / ERR_NETWORK because the proxy page has no ACAO header.
    if (!err.response && (err.code === "ERR_NETWORK" || err.message === "Network Error")) {
        return true;
    }
    return false;
}

function flyWakeDelayMs(attempt: number): number {
    return 2000 * 2 ** (attempt - 1); // 2s, 4s, 8s
}

// Add Supabase JWT to requests when auth is configured
api.interceptors.request.use(async (config) => {
    if (typeof window === "undefined") return config;
    try {
        const { createSupabaseClient } = await import("@/lib/supabase/client");
        const supabase = createSupabaseClient();
        if (supabase) {
            const { data: { session } } = await supabase.auth.getSession();
            if (session?.access_token) {
                config.headers.Authorization = `Bearer ${session.access_token}`;
            }
        }
    } catch {
        // Ignore — auth not configured or not in browser
    }
    return config;
});

// 401 + token gönderildiyse → token reddedildi, sign out ve login'e yönlendir
// Token GÖNDERİLMEDİYSE → timing/race (session henüz hazır değil), sign out YAPMA
// 502/network: Fly scale-to-zero wake — 2s/4s/8s retry so a cold 502 is hidden
// from the UI. Backend thin-boot should bind :8000 before this budget is spent.
api.interceptors.response.use(
    (res) => res,
    async (err: AxiosError) => {
        if (typeof window !== "undefined" && err?.response?.status === 401) {
            const hadToken = !!err?.config?.headers?.Authorization;
            // Debug: 401 sebebini logla (Fly.io logs + backend auth_configured kontrolü)
            if (hadToken) {
                const detail = (err.response?.data as { detail?: string } | undefined)?.detail ?? "unknown";
                console.error(
                    "[Auth 401] Backend token reddetti.",
                    "URL:", err?.config?.url,
                    "Detail:", detail,
                    "→ Fly.io logs kontrol et, CORS_ORIGINS + SUPABASE_* secrets doğrula"
                );
            }
            if (hadToken) {
                try {
                    const { createSupabaseClient } = await import("@/lib/supabase/client");
                    const supabase = createSupabaseClient();
                    if (supabase) {
                        await supabase.auth.signOut();
                    }
                } catch {
                    // ignore
                }
                window.location.href = "/login";
            }
            return Promise.reject(err);
        }

        const config = err.config as RetryConfig | undefined;
        if (config && isFlyWakeFailure(err)) {
            const n = config._retryCount ?? 0;
            if (n < FLY_WAKE_RETRIES && !config.signal?.aborted) {
                const attempt = n + 1;
                config._retryCount = attempt;
                await new Promise((r) => setTimeout(r, flyWakeDelayMs(attempt)));
                return api.request(config);
            }
        }
        return Promise.reject(err);
    }
);

// ---- Types ----
export interface Trade {
    id: number;
    ticker: string;
    entry_date: string;
    entry_price: number;
    stop_loss: number;
    target: number;
    swing_type: string;
    quality_score: number;
    position_size: number;
    max_hold_days: number;
    status: string;
    exit_date?: string;
    exit_price?: number;
    realized_pnl?: number;
    realized_pnl_pct?: number;
    net_pnl?: number;       // maliyet sonrası (yalnız /api/performance)
    net_pnl_pct?: number;
    strategy?: string | null;   // 'GRW' (ana kural) | 'H6S' (eski ana kural) | 'LEGACY' (boş = eski kurallar)
    notes?: string;
    trailing_stop?: number;
    initial_stop?: number;
    atr?: number;
    signal_price?: number;
    current_price?: number;
    unrealized_pnl?: number;
    unrealized_pnl_pct?: number;
    // v13.3: post-exit drift — current vs exit price for closed trades
    since_exit_pct?: number;
    // v13.6: holiday-aware pending entry expectation (from GET /api/pending)
    expected_entry_date?: string;
    expected_entry_label?: string;
    pending_reason?: string;
    pending_note?: string;
    // v3.1: Dual target & partial exit
    target_2?: number;
    partial_exit_price?: number;
    partial_exit_pct?: number;
    execution_warning?: string | null;
    created_at?: string;
    updated_at?: string;
}

export interface Signal {
    ticker: string;
    date?: string;
    signal_type?: string;
    // v14: hangi tetikleyici kapıdan geldi — 'vce_breakout' | 'rvol_thrust'
    trigger_pathway?: string;
    trigger_reason?: string;
    // Son 30 günde hisse ihracı / satış kaydı başvuruları (S-1/S-3/F-x/424B) — işaret, kapı değil
    dilution_filings?: { form: string; date: string }[];
    entry_price: number;
    stop_loss: number;
    target_1: number;
    target_2?: number;
    target: number;
    quality_score: number;              // HAM skor — baraj bu skora uygulanır
    rank_score?: number;                // ham + VCE işaretleri — sıralama ölçütü
    rank_bonus?: number;                // 0 | 5 | 8 | 13
    original_quality_score?: number;
    swing_type?: string;
    swing_type_label?: string;
    hold_days_min?: number;
    hold_days_max?: number;
    type_reason?: string;
    close_position?: number;
    // Momentum
    volume_surge?: number;
    atr_percent?: number;
    atr?: number;
    float_millions?: number;
    market_cap_millions?: number;
    // Swing metrics
    five_day_return?: number;
    ma20_distance?: number;
    rsi?: number;
    swing_ready?: boolean;
    higher_lows?: boolean;
    // Boosters
    high_rvol?: boolean;
    gap_continuation?: boolean;
    higher_highs?: boolean;
    // Göreli güç (SPY'a karşı)
    sector_rs_score?: number;
    is_sector_leader?: boolean;
    // VCE kalite işaretleri (skoru gerçekten kaydıran iki ekleme)
    vce_premium?: boolean;
    vce_tight_coil?: boolean;
    rsi_divergence?: boolean;
    macd_bullish?: boolean;
    // OBV Trend (v3.0)
    obv_accumulation?: boolean;
    obv_distribution?: boolean;
    obv_bonus?: number;
    // Market Regime (v4.0)
    market_regime?: string;
    regime_multiplier?: number;
    regime_confidence?: string;
    // Risk
    target_1_pct?: number;
    target_2_pct?: number;
    stop_loss_pct?: number;
    risk_reward?: number;
    risk_reward_t2?: number;
    position_size?: number;
    risk_amount?: number;
    expected_hold_min?: number;
    expected_hold_max?: number;
    max_hold_date?: string;
    expiration_date?: string;
    volatility_warning?: boolean;
    // Narrative
    narrative?: { full_text?: string; headline?: string; [key: string]: unknown };
    narrative_text?: string;
    narrative_headline?: string;
    // Info
    company_name?: string;
    sector?: string;
    win_probability?: number;
    notes?: string;
}

export interface PerformanceSummary {
    total_trades: number;
    open_trades: number;
    pending_trades: number;
    closed_trades: number;
    wins: number;
    losses: number;
    breakeven: number;
    win_rate: number;
    total_pnl: number;
    total_pnl_pct: number;
    avg_pnl_pct: number;
    avg_win: number;
    avg_loss: number;
    // Maliyet sonrası (gerçek para): gidiş-dönüş maliyet = 2 × slippage_bps_per_side
    cost_round_trip_pct?: number;
    /** Aracı kurum sabit emir ücreti, $ (Midas ABD 1.5) — net P/L'e dahil */
    commission_usd_per_side?: number;
    net_total_pnl?: number;
    net_total_pnl_pct?: number;
    net_avg_pnl_pct?: number;
    net_wins?: number;
    net_losses?: number;
    net_win_rate?: number;
}

// ---- API calls ----

// Trades
export const getTrades = (status?: string) =>
    api.get("/api/trades", { params: status ? { status } : {} }).then((r) => r.data);

export const addTrade = (trade: Partial<Trade>) =>
    api.post("/api/trades", trade).then((r) => r.data);

export const deleteTrade = (id: number) =>
    api.delete(`/api/trades/${id}`).then((r) => r.data);

export const updateTrade = (id: number, updates: Partial<Trade>) =>
    api.patch(`/api/trades/${id}`, updates).then((r) => r.data as { message: string; trade: Trade | null });

export const closeTrade = (id: number, exit_price: number, notes = "") =>
    api.post(`/api/trades/${id}/close`, { exit_price, notes }).then((r) => r.data);

export const updatePrices = () =>
    api.post("/api/trades/update-prices").then((r) => r.data as { message: string; trades: Trade[] });

export const getTradesLastUpdate = () =>
    api.get("/api/trades/last-update").then((r) => r.data);

// Pending
export const getPending = () =>
    api.get("/api/pending").then((r) => r.data);

export const checkPending = () =>
    api.post("/api/pending/check").then((r) => r.data);

export const confirmTrade = (id: number) =>
    api.post(`/api/pending/${id}/confirm`).then((r) => r.data);

// Performance
// strategy: "GRW" (ana strateji) | "LEGACY" (eski kurallar, kontrol grubu) | "H6S" (eski ana kural) | "ALL"
export type StrategyView = "GRW" | "THR" | "H6S" | "LEGACY" | "ALL";
export const getPerformance = (strategy: StrategyView = "ALL") =>
    api.get("/api/performance", { params: strategy === "ALL" ? {} : { strategy } }).then((r) => r.data);

// Scanner — background job (sayfa değiştirsen de scan sürer)
export const startSmallcapScanJob = (params: {
    min_quality?: number;
    top_n?: number;
    portfolio_value?: number;
}) => api.post("/api/scanner/smallcap/start", params, { timeout: 60000 }).then((r) => r.data);

export const getSmallcapScanJob = (jobId: string) =>
    api.get(`/api/scanner/smallcap/job/${encodeURIComponent(jobId)}`, { timeout: 20000 }).then((r) => r.data);

// Scanner — saved history (server-side)
export type SmallcapScanRunMeta = {
    id: number;
    created_at: string;
    job_id?: string | null;
    user_id?: string | null;
    portfolio_value?: number | null;
    request_min_quality?: number | null;
    request_top_n?: number | null;
    effective_min_quality?: number | null;
    effective_top_n?: number | null;
    market_regime?: string | null;
    regime_confidence?: string | null;
};

export type SmallcapScanRunDetail = SmallcapScanRunMeta & {
    stats?: Record<string, unknown> & {
        scanned_members?: ScannedMember[];
        universe_no_signal?: number;
        stocks_scanned?: number;
        stocks_with_data?: number;
        raw_signals?: number;
        filtered_signals?: number;
    };
    signals?: Signal[];
    stale_fallback?: boolean;
};

export const getSmallcapScanHistory = (limit = 20) =>
    api.get("/api/scanner/smallcap/history", { params: { limit }, timeout: 20000 }).then((r) => r.data as { runs: SmallcapScanRunMeta[]; count: number });

export const getSmallcapScanHistoryRun = (runId: number) =>
    api.get(`/api/scanner/smallcap/history/${runId}`, { timeout: 30000 }).then((r) => r.data as SmallcapScanRunDetail);

/** Senkron scan (script / legacy); UI için startSmallcapScanJob kullan */
export const runSmallcapScan = (params: {
    min_quality?: number;
    top_n?: number;
    portfolio_value?: number;
}) => api.post("/api/scanner/smallcap", params, { timeout: 600000 }).then((r) => r.data);

export const trackSignal = (
    signal: Signal & { hold_days_max?: number },
    portfolioValue?: number,
) =>
    api.post("/api/scanner/track", {
        ticker: signal.ticker,
        // Sinyal barının tarihi (tarama günü DEĞİL) — ölçülen giriş t+1 open
        // bu tarihe göre hesaplanır; gönderilmezse backend bugünü basar ve
        // seans içi/hafta sonu taramalarda giriş bir seans geç kayar (t+2).
        date: signal.date,
        entry_price: signal.entry_price,
        stop_loss: signal.stop_loss,
        target_1: signal.target_1 || signal.target,
        target_2: signal.target_2 || signal.target_1 || signal.target,
        swing_type: signal.swing_type || "A",
        quality_score: signal.quality_score,
        position_size: signal.position_size || 100,
        hold_days_max: signal.hold_days_max ?? signal.expected_hold_max ?? 7,
        atr: signal.atr || 0,
        // Boyut sunucuda bu tabana göre YENİDEN hesaplanır (istemci boyutu yalnız
        // üst sınır). Gönderilmezse sunucu 10k varsayar.
        portfolio_value: portfolioValue ?? 10000,
    }).then((r) => r.data);

// Market Regime
export interface RegimeData {
    regime: string;
    confidence: string;
    spy_price?: number;
    ma50?: number;
    ma200?: number;
    vix?: number;
    spy_5d_return?: number;
    /** Son 5 kapanışın kaçı hem 50 hem 200 günlük ortalamanın üstünde (BULL için ≥ 4). */
    bull_days_5?: number | null;
    detected_at?: string;
    /** Present when regime is UNKNOWN (e.g. rate limit, insufficient data). */
    detect_error?: string;
    /** True when live yfinance failed and values come from last DB row. */
    stale_fallback?: boolean;
    fallback_reason?: string;
    /** True when sampled fresh from SPY/^VIX (same path as scanner). */
    live?: boolean;
    /** Otomatik alım şu an açık mı (canlı auto-scan kurallarıyla aynı). */
    entries?: {
        strategy: string;                  // "GRW" | "LEGACY"
        index: string;                     // freni belirleyen endeks ("SPY")
        regime: string | null;
        status: "BLOCKED" | "LIMITED" | "OPEN" | "UNKNOWN";
        max_open?: number;
        auto_scan_enabled?: boolean;
        /** Ana kuralın (GRW) son seans taramaları, en yeni önce. */
        scans?: GrwScan[];
        /** Otomatik işler beklenen seans için çalıştı mı (gece taraması + gölge koşusu). */
        health?: SystemHealth | null;
    } | null;
}

export type JobState = "OK" | "PARTIAL" | "WAITING" | "MISSED";
export interface SystemHealth {
    expected_asof: string;                 // en yeni tamamlanmış seans (ABD kapanış günü)
    next_deadline: string;                 // bu seans için son an: bir sonraki açılış (UTC ISO)
    scan: { state: JobState; last_asof?: string | null; finished_at?: string | null; issue?: string | null };
    shadow: { state: JobState; last_asof?: string | null; finished_at?: string | null;
              overdue_sessions?: number | null; issues: string[] };
}

export interface GrwScan {
    asof: string;                          // taranan seans (kapanış günü)
    finished_at?: string;
    candidates?: number;                   // Finviz ön elemesinden geçen büyük hisse
    fetched?: number;
    current_bar?: number;
    vce?: number;                          // sıkışma sonrası hacimli kırılım
    in_pool?: number;                      // + büyük ve likit
    hits?: number;
    regime?: string;
    deferred?: string | null;
    error?: string | null;
    small_candidates?: number;             // aynı sorgudan gelen 300 mln – 1 mlr $ arası şirket
    detail_n?: number;                     // aday aday ayrıntısı tutulan satır sayısı (0 / yok → ayrıntı yok)
    late_universe?: boolean;               // tarama ertesi gün koştu: Finviz'in günlük süzgeçleri kullanılmadı
    tickers?: { ticker: string; close: number; low?: number; cap?: number; ret_12m: number; outcome: string;
                growth?: GrowthNote; shares?: number; est_stop?: number }[];
    /** Ek AF / AG — ana kural DIŞI isabetler: SML küçük şirket kırılımı (yalnız izleme), THR hacimli sıçrama
     *  (ayrı sanal hesap "THR" alır; outcome = ADDED / NOT_BULL / GROWTH_FAIL / …). */
    wide?: { ticker: string; kind: "SML" | "THR"; close: number; low?: number; ret_12m: number; cap?: number;
             outcome?: string; growth?: GrowthNote }[];
}

/** SEC büyüme denetiminin özeti: satış büyümesi (%), net sonuç bu çeyrek / bir yıl önce, çeyrek sonu. */
export interface GrowthNote {
    known?: boolean; ok?: boolean; quarter_end?: string; sales_growth_pct?: number; ni?: number; ni_prev?: number;
}

/** Tarama ayrıntısının bir satırı: Finviz ön elemesinden gelen aday hangi adımda kaldı. */
export type ScanStep = "HIT" | "THR" | "SML" | "NOT_IN_POOL" | "NO_SIGNAL" | "STALE" | "NO_BARS";
export interface ScanRow {
    t: string;                             // hisse
    cap: number;                           // şirket değeri ($)
    big: boolean;                          // ≥ 1 mlr $ (ana kuralın havuzu)
    step: ScanStep;
    /** NO_SIGNAL: kırılımın ilk tutmayan şartı · NOT_IN_POOL: PRICE / AVG_VOLUME / DOLLAR_VOLUME / CAP */
    why?: string;
    close?: number; chg?: number;          // o günün kapanışı ve günlük değişim (%)
    sq?: number;                           // oynaklık ÷ normali (sakinleşme için < limits.squeeze)
    lvl?: number;                          // aşılması gereken seviye (önceki 20 seansın zirvesi)
    rvol?: number;                         // hacim ÷ 50 günlük ortalama
    sig?: "VCE" | "THR"; dv20?: number; last_bar?: string;
    outcome?: string; ret_12m?: number; growth?: GrowthNote; shares?: number; est_stop?: number; low?: number;
}
export interface ScanDetail {
    asof: string | null;
    has_detail: boolean;
    scan: GrwScan;
    rows: ScanRow[];
    counts: Partial<Record<ScanStep, number>>;
    sessions: { asof: string; finished_at?: string; detail: boolean }[];
    limits: { squeeze: number; lookback: number; rvol: number; price_min: number; cap_min: number; dv20_min: number;
              avgvol_min: number; small_cap_min: number; small_dv20_min: number; thr_gain: number; thr_rvol: number;
              max_stop: number; sma: number; buy_regime: string };
}
export const getScanDetail = (asof?: string): Promise<ScanDetail> =>
    api.get("/api/regime/scan-detail", { params: asof ? { asof } : {} }).then((r) => r.data);

export const getCurrentRegime = (): Promise<RegimeData> =>
    api.get("/api/regime/current").then((r) => r.data);

export const getRegimeHistory = (limit = 30) =>
    api.get(`/api/regime/history?limit=${limit}`).then((r) => r.data);

// Lookup
/** Hisse Sorgula: bir kuralın bu hisse için kararı (api/rule_lookup.py). */
export type RuleVerdict = "BUY" | "NO" | "PAST" | "INFO" | "UNKNOWN";
export interface RuleCheckStep { label: string; ok: boolean | null; detail: string }
export interface RuleResult { code: string; verdict: RuleVerdict; steps: RuleCheckStep[]; note: string }
export interface RuleLookup {
    ticker: string;
    asof: string;
    error?: string;
    bar_date?: string;
    close?: number;
    cap?: number | null;
    ret_12m?: number | null;
    spy?: string | null;
    iwm?: string | null;
    rules?: RuleResult[];
    buys?: string[];
    past_signals?: { breakout?: string | null; thrust?: string | null; pullback?: string | null; dip?: string | null };
    ledger?: { strategy: string; signal_date: string; status: string; reason?: string | null; entry_date?: string | null;
               entry_price?: number | null; exit_date?: string | null; net_pct?: number | null }[];
}

export const lookupTickers = (tickers: string[], portfolio_value = 10000) =>
    api.post("/api/lookup", { tickers, portfolio_value }, { timeout: 300000 }).then((r) => r.data);   // hisse başı birkaç saniye (SEC + fiyat)

// GenAI
export const chatWithAI = (message: string, history: unknown[] = [], verbosity: "brief" | "detailed" = "detailed") =>
    api.post("/api/genai/chat", { message, history, verbosity }).then((r) => r.data);

export const getSignalBrief = (ticker: string, signal: Signal) =>
    api.post("/api/genai/signal-brief", { ticker, signal }).then((r) => r.data);

export const getWeeklyReportAI = () =>
    api.get("/api/genai/weekly-report-ai", { timeout: 120000 }).then((r) => r.data);

export const getModelStatus = () =>
    api.get("/api/genai/model-status").then((r) => r.data);

export const trainModel = () =>
    api.post("/api/genai/train", {}, { timeout: 120000 }).then((r) => r.data);

export const predictSignal = (params: {
    entry_price: number;
    stop_loss: number;
    target: number;
    atr?: number;
    quality_score?: number;
    swing_type?: string;
    max_hold_days?: number;
}) =>
    api.post("/api/genai/predict", params).then((r) => r.data);

// ---- Backtest types ----
export interface BacktestMetrics {
    total_trades: number;
    winning_trades: number;
    losing_trades: number;
    win_rate: number;          // 0-1 float
    profit_factor: number;
    total_pnl_dollar: number;
    total_return: number;      // decimal, e.g. 0.12 = 12%
    max_drawdown: number;      // percent, e.g. -8.5
    avg_win_pct: number;
    avg_loss_pct: number;
    avg_win_dollar: number;
    avg_loss_dollar: number;
    avg_hold_days: number;
    initial_capital: number;
    final_capital: number;
    type_stats?: Record<string, { wins: number; losses: number; total_pnl: number }>;
    exit_stats?: Record<string, { count: number; avg_pnl: number }>;
}

export interface BacktestTrade {
    ticker: string;
    swing_type?: string;
    entry_price: number;
    exit_price: number;
    pnl_pct: number;
    pnl_dollar: number;
    exit_reason?: string;
    /** Engine exit bucket (STOPPED, TARGET, …) — preferred for UI labels */
    status?: string;
    entry_date?: string;
    exit_date?: string;
    /** Actual bars/days held at exit (SmallCap backtest) */
    days_held?: number;
    /** Legacy alias — prefer days_held */
    hold_days?: number;
    shares?: number;
    max_hold_days?: number;
    quality_score?: number;
    /** Lot at open (same as shares on closed trades) */
    initial_shares?: number;
    partial_shares?: number;
}

export interface BacktestEquityPoint {
    date: string;
    portfolio_value: number;
    open_trades?: number;
    market_regime?: string;
    regime_confidence?: string;
    regime_multiplier?: number;
    effective_min_quality?: number;
    effective_top_n?: number;
    request_min_quality?: number;
    request_top_n?: number;
}

export interface BacktestResult {
    period_days: number;
    start_date: string;
    end_date: string;
    tickers_used: string[];
    initial_capital: number;
    /** Finviz evreni geçmişe uygulandıysa survivorship-bias uyarısı (v33) */
    survivorship_warning?: string | null;
    min_quality?: number;
    top_n?: number;
    /** Tickers with enough bars to participate in simulation */
    data_stocks?: number;
    params?: {
        min_quality: number;
        top_n: number;
        /** null = canlı ürün gibi sınırsız (yalnız rejim kapasitesi) */
        max_concurrent: number | null;
        slippage_bps_per_side?: number;
        commission_usd_per_side?: number;
        partial_at_t1_fraction?: number;
        cooldown_days?: number;
        live_parity?: boolean;
    };
    /** Walk-forward funnel: signals, pending, entry skips */
    diagnostics?: Record<string, number>;
    metrics: BacktestMetrics;
    equity_curve: BacktestEquityPoint[];
    trades: BacktestTrade[];
    error?: string;
}

// Backtest — 5-min timeout for long operations
export const runBacktest = (params: {
    period_days: number;
    initial_capital: number;
    /** Verilmezse canlı ürünle birebir (sınırsız + canlı eşik/top N) */
    max_concurrent?: number;
    min_quality?: number;
    top_n?: number;
    tickers?: string[];
}) =>
    api.post<BacktestResult>("/api/backtest/smallcap", params, { timeout: 300000 })
        .then((r) => r.data);

/** Small-cap JSON from GET /api/settings (matches backend SmallCapSettings). */
export type SmallCapSettingsJSON = Record<string, unknown>;

export type SmallCapSettingsPutResponse = {
    ok: boolean;
    settings: SmallCapSettingsJSON;
};

/** Backend hem `/api/settings` hem `/api/settings/` kabul eder (307 yok). */
export const fetchSmallCapSettings = () =>
    api.get<SmallCapSettingsJSON>("/api/settings").then((r) => r.data);

export const updateSmallCapSettings = (body: SmallCapSettingsJSON) =>
    api.put<SmallCapSettingsPutResponse>("/api/settings", body).then((r) => r.data);

export const resetSmallCapSettings = () =>
    api.post<SmallCapSettingsPutResponse>("/api/settings/reset").then((r) => r.data);


// ── Sinyal Karnesi (forward-return tracking) ─────────────────────────────
// Motorun ürettiği TÜM ham sinyaller (eşik-altı dahil) burada izlenir. Eşiğin
// doğru yerde olup olmadığını ancak "almadıklarımızın" sonucuyla ölçebiliriz.
export type EdgeAgg = {
    n: number;
    mean: number;
    median: number;
    win_rate: number;
} | null;

export type EdgeBucket = {
    label: string;
    n: number;
    pending: number;
    mean: number | null;
    win_rate: number | null;
};

export type EdgeSide = {
    n: number;
    mean: number | null;
    median?: number | null;
    win_rate: number | null;
    best?: number | null;
    worst?: number | null;
    ci95_low?: number | null;
    ci95_high?: number | null;
    standard_error?: number | null;
    p_value_positive?: number | null;
    groups?: number;
};

export type EdgeSignal = {
    ticker: string;
    signal_date: string;
    quality: number | null;
    swing_type: string | null;
    pathway: string | null;
    regime: string | null;
    entry_open: number | null;
    r3: number | null;
    r5: number | null;
    r10: number | null;
    mfe10: number | null;
    mae10: number | null;
    status: string;
    kind?: "signal" | "universe" | string | null;
    reject_reason?: string | null;
    effective_min_quality?: number | null;
    is_actionable?: number | boolean | null;
    policy_version?: string | null;
};

export type EdgeRejectReason = {
    reason: string;
    n: number;
    pending: number;
    n_mature: number;
    mean: number | null;
    win_rate: number | null;
};

export type EdgeUniverse = {
    n_tracked: number;
    n_complete: number;
    aggregates: Record<string, EdgeAgg>;
    r10: EdgeSide;
    reject_reasons: EdgeRejectReason[];
};

export type EdgeTracking = {
    n_tracked: number;
    n_complete: number;
    aggregates: Record<string, EdgeAgg>;
    mfe10: EdgeAgg;
    mae10: EdgeAgg;
    quality_buckets: EdgeBucket[];
    threshold_split: {
        reference: number;
        above: EdgeSide;
        below: EdgeSide;
    };
    policy_split?: {
        version: string;
        floors: Record<string, number>;
        eligible: EdgeSide;
        excluded: EdgeSide;
        legacy_inferred_rows: number;
    };
    matched_edge?: EdgeSide & {
        matched_signals: number;
        matched_dates: number;
        method: string;
    };
    robustness?: {
        unique_tickers: number;
        unique_dates: number;
        equal_ticker_weighted: EdgeSide;
        date_clustered: EdgeSide;
        without_best_trade: EdgeSide;
        top_trade_contribution_pct: number | null;
    };
    verdict?: {
        status: "early" | "confirmed" | "inconclusive" | "negative";
        label: string;
        minimum_signals: number;
        minimum_dates: number;
    };
    harness_expectation: Record<string, string>;
    signals: EdgeSignal[];
    universe?: EdgeUniverse;
    cohort_split?: {
        signal: EdgeSide;
        universe: EdgeSide;
    };
    universe_rows?: EdgeSignal[];
};

export const REJECT_REASON_LABELS: Record<string, string> = {
    no_trigger: "Tetik yok",
    filter_failed: "Filtre",
    rsi_gate: "RSI kapısı",
    swing_not_ready: "Swing hazır değil",
    stage_rejected: "Weinstein evresi",
    insufficient_data: "Veri yetersiz",
    no_data: "Fiyat alınamadı",
    scan_error: "Tarama hatası",
    quality_type_a: "Tip A tabanı",
    quality_type_b: "Tip B tabanı",
    quality_type_c: "Tip C tabanı",
    quality_type_s: "Tip S tabanı",
    unknown: "Bilinmiyor",
};

export type ScannedMember = {
    ticker: string;
    kind: "signal" | "universe" | string;
    date?: string | null;
    quality?: number | null;
    reject_reason?: string | null;
    pathway?: string | null;
};

export const getEdgeTracking = (refresh = false) =>
    api.get<EdgeTracking>(`/api/scanner/smallcap/edge-tracking?refresh=${refresh}`,
        { timeout: 180000 }).then((r) => r.data);

// ── Gölge sinyaller (H4 içeriden alım, H5 bilanço sürprizi) — ileri test, gerçek para yok ──
export type ShadowGate = {
    status: "TOPLANIYOR" | "TERFİ ADAYI" | "KALDI" | "BELİRSİZ" | string;
    F1_sample: boolean;
    F2_net_ci_gt0: boolean;
    F3_beats_iwm: boolean;
    F4_maxdd_lt35: boolean;
    need_closed: number;
    need_months: number;
};

export type ShadowStrategyReport = {
    strategy: "H4" | "H5" | string;
    counts: Record<string, number>;
    closed: number;
    eligible_closed: number;
    late_decisions: number;
    warmup: number;
    months_live: number;
    net_mean?: number;
    net_median?: number;
    win_rate?: number;
    net_ci95?: [number | null, number | null];
    excess_iwm_mean?: number;
    portfolio_10pct: { total_pct: number; max_dd_pct: number; taken: number };
    /** Ek AE (yalnız GRW): aynı işlemler, kayıp serisi freni olmadan. */
    portfolio_no_brake?: { total_pct: number; max_dd_pct: number; taken: number };
    /** Kıyas endeksinin al-tut getirisi (alan adı tarihsel; MOM'da SPY — bkz. benchmark). */
    iwm_buy_hold_pct: number | null;
    /** Değerlendirme maliyeti (% gidiş-dönüş), emir başına sabit ücret ($) ve kıyas endeksi. */
    cost_pct?: number;
    fee_per_order?: number;
    benchmark?: string;
    sizing?: { risk: number; cold: number; streak: number; max_frac: number };   // GRW: risk tabanlı boyut (Ek W)
    gate: ShadowGate;
};

export type ShadowTrade = {
    id: number;
    strategy: string;
    ticker: string;
    event_date: string;
    signal_date: string;
    decided_at: string;
    key: number | null;
    status: "PENDING" | "OPEN" | "CLOSED" | "SKIPPED" | string;
    reason: string | null;
    entry_date: string | null;
    entry_price: number | null;
    stop: number | null;
    exit_date: string | null;
    exit_price: number | null;
    exit_reason: string | null;
    bars: number | null;
    ret_pct: number | null;
    net_pct: number | null;
    iwm_ret: number | null;
    mark_price: number | null;
    mark_date: string | null;
    late_decision: number | null;
    warmup: number | null;
    /** Ek Y: GRW kaydına yazılan okuma notu (yalnız kayıt; GRW'nin kararını değiştirmez) */
    reading?: ShadowReading | null;
};

export type ShadowReading = {
    status: "OK" | "NO_LLM" | "PARSE_ERROR" | "ERROR" | string;
    verdict?: "AL" | "ATLA";
    reasons?: string[];
    red_flags?: string[];
    late?: number;                      // 1 = açılıştan sonra yazıldı → değerlendirmeye girmez
    read_at?: string;
    provider?: string;
    model?: string;
    error?: string;
};

/** Ek Y değerlendirmesi: okumanın AL dedikleri ile ATLA dedikleri (yalnız zamanında okunmuş GRW işlemleri). */
export type ShadowReadingReport = {
    groups: Record<"AL" | "ATLA", { n: number; closed: number; mean_net: number | null }>;
    read: number; late: number; missing: number; closed: number;
    need_closed: number; need_group: number;
    Y1: boolean | null; Y2: boolean | null;
    status: "TOPLANIYOR" | "GEÇTİ" | "KALDI" | string;
    deadline: string;
};

// Aynı dönemde canlı ürünün paper işlemleri (H6 ile aynı 50 bps maliyet) — Ek F kıyası
export type ShadowChampion = {
    since: string; closed: number; cost_pct: number; label: string;
    gross_mean?: number; net_mean?: number; win_rate?: number;
    // Ek H ileri ölçümü: girişten önceki 30 günde hisse ihracı başvurusu olan / olmayan işlemler
    dilution_split?: { dilution: { closed: number; net_mean: number | null };
                       clean: { closed: number; net_mean: number | null }; unflagged: number };
};

/** Gölge koşusunun sağlığı (runner.run_health): kaçırılan seans, eksik koşu, zamanında mı. */
export type ShadowHealth = {
    expected_asof: string;              // en yeni tamamlanmış seans
    last_asof: string | null;           // son koşunun seansı
    decided_at: string | null;
    next_deadline: string;              // expected_asof kararının son anı (girişin açılışı, UTC ISO)
    overdue_sessions: number | null;    // son tarihi geçtiği halde koşu görmemiş seans sayısı
    complete: boolean;
    on_time: boolean | null;
    issues: string[];
};

export type ShadowData = {
    report: { asof: string; live_start: string; params_sha256: string; params_h6_sha256?: string;
              strategies: Record<string, ShadowStrategyReport>;
              champion?: ShadowChampion | null; reading?: ShadowReadingReport | null } | null;
    health?: ShadowHealth | null;
    last_run: Record<string, unknown> | null;
    live_start: string | null;
    h4_observation_start: string | null;
    trades: ShadowTrade[];
    total_trades: number;
    /** Defterin tamamı: {kural: {durum: adet}}. ``trades`` her kuraldan yalnız en yeni ``per_rule`` kaydı taşır. */
    totals?: Record<string, Record<string, number>>;
    per_rule?: number;
};

export const getShadow = () =>
    api.get<ShadowData>("/api/shadow", { timeout: 60000 }).then((r) => r.data);

// ── Midas Emirleri: ana kural GRW (büyüme + kırılım) — açılışta AL / açılışta SAT / TUT ──
// H6S alanları (stop_distance = k×ATR, sell_day = 8. seans, hold_sessions, stop_atr) yalnız legacy_h6s bloğunda dolu.
export type OrderBuy = { ticker: string; shares: number; est_price: number; est_cost: number; stop_distance: number;
    est_stop: number; buy_day: string; sell_day: string | null; overdue: boolean; trade_id?: number;
    /** GRW: kırılım gününün dibi — açılış bunun altındaysa alınmaz; stop = max(dip, alış − %8) */
    signal_low?: number } & OrderWhy;
/** Neden bulundu: sinyal günü + o günün tarama kaydından 12 aylık getiri ve büyüme rakamları (kayıt varsa). */
export type OrderWhy = { found_day?: string | null; ret_12m?: number; growth?: GrowthNote };
export type OrderPos = { ticker: string; shares: number; entry_price: number; stop: number; entry_day: string;
    sell_day: string | null; current_price?: number | null; overdue: boolean; trade_id?: number;
    /** Son gece denetimindeki hâli: fiyat ve tarihi, kâr/zarar, elde kaç seans, stopa ve satış çizgisine uzaklık */
    last_price?: number; price_day?: string; pnl_pct?: number; pnl_usd?: number; sessions?: number;
    to_stop_pct?: number; sma_level?: number; to_sma_pct?: number } & OrderWhy;
export type OrdersPlan = { strategy?: string; session: string; account: number; held: number; free: number;
    loss_streak_brake?: boolean;
    /** Ek M: başlangıç tutarı; account = bileşik özsermaye (başlangıç + kapanmış net) */
    start?: number; idle_pct?: number; fee_per_order?: number;
    /** GRW */ max_stop_pct?: number; risk_pct?: number; sma?: number;
    /** H6S */ hold_sessions?: number; stop_atr?: number;
    buy: OrderBuy[]; sell: OrderPos[]; hold: OrderPos[] };
export type OrdersData = OrdersPlan & { legacy_h6s?: OrdersPlan | null; /** Ek AG: sıçrama hesabı (ayrı sanal hesap) */ thr?: OrdersPlan | null };
export const getOrders = () => api.get<OrdersData>("/api/orders").then((r) => r.data);

/** Ana kural canlıda geçmiş testteki gibi mi davranıyor (api/rule_check.py; yalnız strategy=GRW). */
export interface RuleCheck {
    status: "BEKLIYOR" | "UYUMLU" | "ALARM";
    closed: number;
    min_trades: number;
    flags: string[];
    win_rate_pct?: number;
    avg_win_pct?: number | null;
    avg_loss_pct?: number | null;
    expectancy_r?: number | null;
    avg_winner_r?: number | null;
    avg_loser_r?: number | null;
    net_total_pct?: number;
    top5_excluded_return_pct?: number | null;
    max_dd_pct?: number;
    reference: Record<string, [number, number]>;
    limits: { win_rate_pct: [number, number]; winner_to_loser_r: number; max_dd_pct: number };
}
