"use client";
import { useState } from "react";
import { lookupTickers, trackSignal } from "@/lib/api";
import type { RuleLookup } from "@/lib/api";
import { RuleVerdicts } from "@/components/RuleVerdicts";
import { Zap, Plus, CheckCircle, XCircle, Circle, ChevronDown, ChevronUp } from "lucide-react";

// ── Label maps (engine stage/filter adlarının Türkçe karşılıkları) ────────
const FILTER_LABELS: Record<string, string> = {
    market_cap: "Piyasa Değeri",
    dollar_volume: "Dolar Hacim (likidite)",
    atr_percent: "Volatilite (ATR%)",
    float: "Float (Halka Açık Pay)",
    earnings: "Kazanç Raporu",
    price: "Fiyat",
};
const TRIGGER_LABELS: Record<string, string> = {
    vce_breakout: "VCE — Sıkışma Kırılımı (ANA TETİK)",
    rvol_thrust: "RVOL İtişi — Anormal Hacim (2. YOL)",
    volume_surge: "Hacim Patlaması (Volume Surge)",
    atr_percent: "Volatilite Genişlemesi (ATR%)",
    breakout: "Breakout (Direnç Kırılımı)",
    continuation: "Trend Devamı (Continuation)",
};

// Kurulum durumu — "sinyal yok" cevabını eyleme dönüştüren röntgen
const SETUP_STATE: Record<string, { label: string; color: string; bg: string; icon: string }> = {
    ARMED: { label: "KURULUM HAZIR — tetik bekleniyor", color: "var(--yellow)", bg: "rgba(234,179,8,0.10)", icon: "🎯" },
    BUILDING: { label: "KURULUM OLUŞUYOR", color: "var(--accent)", bg: "rgba(59,130,246,0.10)", icon: "🔧" },
    EXTENDED: { label: "AŞIRI UZAMIŞ — kovalama riski", color: "var(--red)", bg: "rgba(239,68,68,0.08)", icon: "🚫" },
    BROKEN: { label: "TREND KIRIK", color: "var(--red)", bg: "rgba(239,68,68,0.08)", icon: "📉" },
    NONE: { label: "KURULUM YOK", color: "var(--text-muted)", bg: "rgba(0,0,0,0.2)", icon: "⚪" },
};
const SWING_LABELS: Record<string, string> = {
    five_day_momentum: "5-Günlük Momentum",
    above_ma20: "20-Gün Ort. Üzerinde",
    higher_lows: "Yükselen Dipler",
    multi_day_volume: "Çok-Gün Hacim Trendi",
    overextension: "Aşırı Uzama Kontrolü",
};

type AnalysisResult = {
    rules?: RuleLookup;
    ticker: string;
    status?: string;
    message?: string;        // error message
    company_name?: string;
    sector?: string;
    market_cap?: number;
    float_shares?: number;
    strategy?: string;
    swing_ready?: boolean;
    filter_passed?: boolean;
    trigger_passed?: boolean;
    rejection_reason?: string;
    // Hangi bara göre değerlendirildi (sağlayıcı arızasında bayat olabilir)
    data_as_of?: string;
    expected_session?: string;
    sessions_behind?: number;
    stale_warning?: string;
    rsi?: number;
    five_day_return?: number;
    quality_score?: number;
    swing_type?: string;
    hold_days?: [number, number];
    type_reason?: string;
    entry_price?: number;
    stop_loss?: number;
    target_1?: number;
    target_2?: number;
    position_size?: number;
    volume_surge?: number;
    atr_percent?: number;
    atr?: number;
    // OBV Trend (v3.0)
    obv_accumulation?: boolean;
    obv_distribution?: boolean;
    obv_bonus?: number;
    // Market Regime (v3.0)
    market_regime?: string;
    regime_multiplier?: number;
    // Kurulum röntgeni — reddedilse bile eyleme dönüşen tetik/geçersizlik seviyeleri
    setup?: {
        state?: string;
        trigger_price?: number | null;
        distance_to_trigger_pct?: number | null;
        invalidation_price?: number | null;
        squeeze_ratio?: number | null;
        squeeze_ok?: boolean;
        required_rvol?: number | null;
        current_rvol?: number | null;
        ma20_distance_pct?: number | null;
        note?: string;
    } | null;
    // nested diagnostic
    filter_details?: { filters?: Record<string, { passed: boolean; reason: string }> };
    trigger_details?: { triggers?: Record<string, { passed: boolean; reason: string; optional?: boolean }>; volume_surge?: number; atr_percent?: number };
    swing_details?: Record<string, { passed?: boolean; return?: number; value?: number; distance?: number }>;
};

// ── Helper components ──────────────────────────────────────────────────────
function Icon({ passed, muted }: { passed?: boolean; muted?: boolean }) {
    if (muted) return <span style={{ color: "var(--text-muted)", opacity: 0.35, display: "flex" }}><Circle size={14} /></span>;
    if (passed) return <span style={{ color: "var(--green)", display: "flex" }}><CheckCircle size={14} /></span>;
    return <span style={{ color: "var(--red)", display: "flex" }}><XCircle size={14} /></span>;
}

function DetailRow({ icon, label, reason, warn }: { icon: boolean; label: string; reason: string; warn?: boolean }) {
    return (
        <div className="lookup-detail-row">
            <Icon passed={icon} />
            <span className="lookup-detail-label">{label}</span>
            <span className="lookup-detail-reason" style={{ color: icon ? "var(--text-muted)" : warn !== false ? "var(--red)" : "var(--text-secondary)", fontWeight: icon ? 400 : 600 }}>{reason}</span>
        </div>
    );
}

function StageRow({ label, passed, muted }: { label: string; passed?: boolean; muted?: boolean }) {
    const color = muted ? "var(--text-muted)" : passed ? "var(--green)" : "var(--red)";
    return (
        <div className="lookup-stage-row" style={{ color, opacity: muted ? 0.45 : 1 }}>
            <Icon passed={passed} muted={muted} />
            <span className="lookup-stage-label">{label}</span>
        </div>
    );
}

/**
 * Kurulum röntgeni paneli.
 *
 * "SWING HAZIR DEĞİL" tek başına eyleme dönüşmüyordu: kullanıcı elinde hiçbir
 * seviye olmadan kalıyordu. Tetik fiyatı ve geçersizlik seviyesi motorda zaten
 * hesaplanıyor — bu panel onları gösterir. Kapı kararlarını DEĞİŞTİRMEZ.
 */
function SetupPanel({ setup }: { setup: NonNullable<AnalysisResult["setup"]> }) {
    const meta = SETUP_STATE[setup.state ?? "NONE"] ?? SETUP_STATE.NONE;
    const dist = setup.distance_to_trigger_pct;
    const armed = setup.state === "ARMED";

    return (
        <div style={{
            marginBottom: 18, padding: "14px 16px", borderRadius: 10,
            background: meta.bg, border: `1px solid ${meta.color}40`,
        }}>
            <div style={{ fontSize: "0.72rem", fontWeight: 700, letterSpacing: "0.05em", color: meta.color, marginBottom: 10 }}>
                {meta.icon} {meta.label}
            </div>

            {(armed || setup.state === "BUILDING") && setup.trigger_price != null && (
                <div style={{ display: "flex", gap: 22, flexWrap: "wrap", marginBottom: 10 }}>
                    <div>
                        <div style={{ fontSize: "0.65rem", color: "var(--text-muted)" }}>TETİK FİYATI</div>
                        <div style={{ fontWeight: 700, color: meta.color }}>
                            ${setup.trigger_price.toFixed(2)}
                            {dist != null && (
                                <span style={{ fontSize: "0.72rem", fontWeight: 400, color: "var(--text-muted)", marginLeft: 6 }}>
                                    ({dist >= 0 ? "+" : ""}{dist.toFixed(1)}%)
                                </span>
                            )}
                        </div>
                    </div>
                    {setup.invalidation_price != null && (
                        <div>
                            <div style={{ fontSize: "0.65rem", color: "var(--text-muted)" }}>GEÇERSİZLİK</div>
                            <div style={{ fontWeight: 700, color: "var(--red)" }}>${setup.invalidation_price.toFixed(2)}</div>
                        </div>
                    )}
                    {setup.required_rvol != null && (
                        <div>
                            <div style={{ fontSize: "0.65rem", color: "var(--text-muted)" }}>GEREKEN HACİM</div>
                            <div style={{ fontWeight: 700, color: "var(--text-secondary)" }}>
                                {setup.required_rvol.toFixed(1)}x
                                {setup.current_rvol != null && (
                                    <span style={{ fontSize: "0.72rem", fontWeight: 400, color: "var(--text-muted)", marginLeft: 6 }}>
                                        (şu an {setup.current_rvol.toFixed(1)}x)
                                    </span>
                                )}
                            </div>
                        </div>
                    )}
                    {setup.squeeze_ratio != null && (
                        <div>
                            <div style={{ fontSize: "0.65rem", color: "var(--text-muted)" }}>SIKIŞMA</div>
                            <div style={{ fontWeight: 700, color: setup.squeeze_ok ? "var(--green)" : "var(--text-secondary)" }}>
                                bazın %{(setup.squeeze_ratio * 100).toFixed(0)}'i
                            </div>
                        </div>
                    )}
                </div>
            )}

            {setup.note && (
                <div style={{ fontSize: "0.8rem", lineHeight: 1.5, color: "var(--text-secondary)" }}>{setup.note}</div>
            )}
        </div>
    );
}

function ResultCard({ r, onAdd, adding }: { r: AnalysisResult; onAdd: (r: AnalysisResult) => void; adding: boolean }) {
    const [open, setOpen] = useState(true);

    const isSignal = r.swing_ready === true;
    const isError = r.status === "error";
    const filterOk = r.filter_passed === true;
    const triggerOk = r.trigger_passed === true;
    const swingOk = r.swing_ready === true;

    const mcapB = ((r.market_cap ?? 0) / 1e9).toFixed(2);
    const floatM = ((r.float_shares ?? 0) / 1e6).toFixed(0);
    const rsi = r.rsi ?? 0;
    const five_d = r.five_day_return ?? 0;

    return (
        <div className="glass-card" style={{ marginBottom: 16, overflow: "hidden" }}>
            {/* Header row */}
            <div
                className="lookup-card-header"
                style={{
                    background: isSignal ? "rgba(34,197,94,0.06)" : isError ? "rgba(245,158,11,0.06)" : "rgba(239,68,68,0.06)",
                    borderBottom: open ? "1px solid var(--border-muted)" : "none",
                }}
                onClick={() => setOpen(o => !o)}
            >
                <div className="lookup-card-header-main">
                    <span style={{ color: isSignal ? "var(--green)" : isError ? "var(--yellow)" : "var(--red)", display: "flex", flexShrink: 0 }}>
                        {isSignal ? <CheckCircle size={20} /> : <XCircle size={20} />}
                    </span>
                    <div className="lookup-card-header-info">
                        <div className="lookup-card-title">
                            <span>{r.ticker}</span>
                            <span className="lookup-card-subtitle">{r.company_name} | {r.sector}</span>
                        </div>
                        <div style={{ fontSize: "0.7rem", fontWeight: 700, letterSpacing: "0.05em", marginTop: 2, color: isSignal ? "var(--green)" : isError ? "var(--yellow)" : "var(--red)" }}>
                            {isSignal ? "✅ SWING HAZIR" : isError ? `⚠️ HATA — ${r.message}` : "❌ SWING HAZIR DEĞİL"}
                        </div>
                        {/* Hangi bara göre karar verildi — sağlayıcı arızasında bayat olabilir */}
                        {r.data_as_of && (
                            <div style={{ fontSize: "0.65rem", marginTop: 3, color: (r.sessions_behind ?? 0) >= 1 ? "var(--yellow)" : "var(--text-muted)" }}>
                                📅 bar: {r.data_as_of}
                                {(r.sessions_behind ?? 0) >= 1 && ` — ${r.sessions_behind} seans ESKİ (beklenen ${r.expected_session})`}
                            </div>
                        )}
                    </div>
                </div>
                {/* Quick metrics */}
                <div className="lookup-card-metrics">
                    {[
                        { label: "STRATEJİ", value: r.strategy || "SmallCap" },
                        { label: "RSI", value: `${rsi.toFixed(0)} ${rsi < 30 ? "🟢" : rsi > 70 ? "🔴" : "⚪"}` },
                        { label: "5-GÜN", value: `${five_d >= 0 ? "+" : ""}${five_d.toFixed(0)}%` },
                        { label: "FLOAT", value: `${floatM}M` },
                        { label: "M.CAP", value: `$${mcapB}B` },
                    ].map(({ label, value }) => (
                        <div key={label} className="lookup-metric-item">
                            <div style={{ color: "var(--text-muted)" }}>{label}</div>
                            <div style={{ color: "var(--text-secondary)", fontWeight: 700 }}>{value}</div>
                        </div>
                    ))}
                    <span style={{ color: "var(--text-muted)", display: "flex", flexShrink: 0 }}>
                        {open ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
                    </span>
                </div>
            </div>

            {open && !isError && (
                <div style={{ padding: "18px 20px" }}>
                    {/* ── Bayat veri uyarısı ────────────────────────────────────── */}
                    {r.stale_warning && (
                        <div style={{
                            marginBottom: 16, padding: "10px 14px", borderRadius: 8,
                            background: "rgba(234,179,8,0.10)", border: "1px solid rgba(234,179,8,0.35)",
                            fontSize: "0.78rem", lineHeight: 1.5, color: "var(--yellow)",
                        }}>
                            ⚠️ <strong>Veri güncel değil.</strong> {r.stale_warning}
                        </div>
                    )}

                    {/* ── Stage tracker ──────────────────────────────────────────── */}
                    {!isSignal && (
                        <div style={{ marginBottom: 18 }}>
                            <div style={{ fontSize: "0.7rem", color: "var(--text-muted)", fontWeight: 700, letterSpacing: "0.05em", marginBottom: 8 }}>ANALİZ AŞAMALARI</div>
                            <StageRow label="Aşama 1: Filtreler (Market Cap, Volume, ATR%, Float, Earnings)" passed={filterOk} />
                            <StageRow label="Aşama 2: Sinyal Tetikleyiciler (Volume Patlama, Volatilite, Breakout)" passed={filterOk ? triggerOk : undefined} muted={!filterOk} />
                            <StageRow label="Aşama 3: Swing Onayı (5-Gün Momentum, MA20 Üzerinde, Higher Lows)" passed={triggerOk ? swingOk : undefined} muted={!triggerOk} />
                        </div>
                    )}

                    {/* ── Kurulum röntgeni: reddedildiğinde de eyleme dönüşen seviyeler ── */}
                    {!isSignal && r.setup && <SetupPanel setup={r.setup} />}

                    {/* ── STAGE 1: Filter detail ───────────────────────────────── */}
                    {r.filter_details && (
                        <div style={{ marginBottom: 16 }}>
                            <div style={{ fontSize: "0.72rem", color: "var(--text-muted)", fontWeight: 700, letterSpacing: "0.05em", marginBottom: 8 }}>📊 AŞAMA 1 — FİLTRELER</div>
                            <div style={{ background: "rgba(0,0,0,0.2)", borderRadius: 8, padding: "8px 14px" }}>
                                {Object.entries(r.filter_details.filters ?? {}).map(([k, v]) => (
                                    <DetailRow key={k} icon={v.passed} label={FILTER_LABELS[k] || k} reason={v.reason} />
                                ))}
                            </div>
                            {!filterOk && (
                                <>
                                    <div style={{ marginTop: 10, padding: "8px 14px", background: "rgba(239,68,68,0.08)", border: "1px solid rgba(239,68,68,0.2)", borderRadius: 8, fontSize: "0.82rem", color: "var(--red)" }}>
                                        ⛔ Filtrelerden geçemedi — sonraki aşamalar test edilmedi.
                                    </div>
                                    {/* Context tip */}
                                    {(() => {
                                        const failedEntry = Object.values(r.filter_details?.filters ?? {}).find(v => !v.passed);
                                        const reason = failedEntry?.reason ?? "";
                                        const tip =
                                            reason.includes("Market cap") ? "💡 Piyasa değeri small-cap aralığının ($250M–$2.5B) dışında." :
                                                reason.includes("Float") ? "💡 Float çok yüksek. Düşük float'lu hisseler daha patlayıcı hareket eder." :
                                                    reason.includes("Volume") ? "💡 Ortalama işlem hacmi çok düşük — likidite riski." :
                                                        reason.includes("ATR") ? "💡 Volatilite çok düşük — swing trade için yeterli hareket potansiyeli yok." :
                                                            reason.includes("unverified") || reason.includes("check error") ? "💡 Bilanço tarihi iki kaynaktan da alınamadı — emin olunamadığı için güvenli tarafta elendi. Biraz sonra tekrar deneyin." :
                                                                reason.includes("Earnings") ? "💡 Kazanç raporu yakında — rapor sonrası büyük düşüş riski." : "";
                                        return tip ? <div style={{ marginTop: 6, fontSize: "0.78rem", color: "var(--text-muted)" }}>{tip}</div> : null;
                                    })()}
                                </>
                            )}
                        </div>
                    )}

                    {/* ── STAGE 2: Trigger detail (only if filters passed) ──────── */}
                    {filterOk && r.trigger_details && (
                        <div style={{ marginBottom: 16 }}>
                            <div style={{ fontSize: "0.72rem", color: "var(--text-muted)", fontWeight: 700, letterSpacing: "0.05em", marginBottom: 8 }}>🎯 AŞAMA 2 — SİNYAL TETİKLEYİCİLER</div>
                            <div style={{ background: "rgba(0,0,0,0.2)", borderRadius: 8, padding: "8px 14px" }}>
                                {Object.entries(r.trigger_details.triggers ?? {}).map(([k, v]) => (
                                    <DetailRow key={k} icon={v.passed}
                                        label={(TRIGGER_LABELS[k] || k) + (v.optional ? " (opsiyonel)" : "")}
                                        reason={v.reason}
                                        warn={!v.optional}
                                    />
                                ))}
                            </div>
                            {!triggerOk && (
                                <>
                                    <div style={{ marginTop: 10, padding: "8px 14px", background: "rgba(239,68,68,0.08)", border: "1px solid rgba(239,68,68,0.2)", borderRadius: 8, fontSize: "0.82rem", color: "var(--red)" }}>
                                        {(() => {
                                            const vceReason = r.trigger_details?.triggers?.vce_breakout?.reason ?? "";
                                            return `⛔ Sinyal yok — VCE kurulumu oluşmadı. ${vceReason}`;
                                        })()}
                                    </div>
                                    <div style={{ marginTop: 6, fontSize: "0.78rem", color: "var(--text-muted)" }}>
                                        {(() => {
                                            const vceReason = r.trigger_details?.triggers?.vce_breakout?.reason ?? "";
                                            if (vceReason.includes("No squeeze"))
                                                return "💡 Volatilite henüz sıkışmamış (yay gerilmemiş). Sistem, ATR son bazının %80'inin altına inip ardından kırılım gelmesini bekler — bu hisse şu an o fazda değil.";
                                            if (vceReason.includes("No breakout"))
                                                return "💡 Fiyat henüz 20 günlük zirveyi kırmadı. Sıkışma varsa izleme listesinde tut — kırılım günü hacimle gelirse sinyal oluşur.";
                                            if (vceReason.includes("Volume too low"))
                                                return "💡 Kırılım var ama hacim teyidi yok (1.5x gerekli). Hacimsiz kırılımlar istatistiksel olarak güvenilmez — sistem bilinçli bekliyor.";
                                            if (vceReason.includes("Below MA50"))
                                                return "💡 Hisse MA50 altında — uptrend şartı sağlanmıyor. Düşüş trendindeki kırılımlar tuzak olma eğiliminde.";
                                            if (vceReason.includes("Weak close") || vceReason.includes("Red/flat"))
                                                return "💡 Kırılım günü kapanış zayıf — alıcılar günü kontrol edemedi. Güçlü kapanış (günün üst %40'ı) şart.";
                                            return "💡 VCE: sıkışan volatilite + 20 gün zirve kırılımı + hacim + güçlü kapanış. Bu hisse şu an bu kurulumda değil — sinyalsizlik de bir karardır.";
                                        })()}
                                    </div>
                                </>
                            )}
                        </div>
                    )}

                    {/* ── STAGE 3: Swing confirmation detail (only if triggers passed) */}
                    {triggerOk && r.swing_details && (
                        <div style={{ marginBottom: 16 }}>
                            <div style={{ fontSize: "0.72rem", color: "var(--text-muted)", fontWeight: 700, letterSpacing: "0.05em", marginBottom: 8 }}>✨ AŞAMA 3 — SWING ONAY</div>
                            <div style={{ background: "rgba(0,0,0,0.2)", borderRadius: 8, padding: "8px 14px" }}>
                                {Object.entries(r.swing_details).map(([k, v]) => {
                                    if (typeof v !== "object" || v === null) return null;
                                    const label = SWING_LABELS[k] || k;
                                    const passed = v.passed;
                                    const detail = v.return !== undefined ? `${(v.return ?? 0) >= 0 ? "+" : ""}${(v.return ?? 0).toFixed(1)}%` :
                                        v.distance !== undefined ? `${(v.distance ?? 0) >= 0 ? "+" : ""}${(v.distance ?? 0).toFixed(1)}% uzaklık` :
                                            v.value !== undefined ? String(v.value) : "";
                                    return (
                                        <div key={k} className="lookup-detail-row">
                                            <Icon passed={passed === undefined ? undefined : passed} muted={passed === undefined} />
                                            <span className="lookup-detail-label">{label}</span>
                                            <span className="lookup-detail-reason" style={{ color: passed === false ? "var(--red)" : "var(--text-muted)" }}>{detail}</span>
                                        </div>
                                    );
                                })}
                            </div>
                            {!swingOk && (
                                <>
                                    <div style={{ marginTop: 10, padding: "8px 14px", background: "rgba(239,68,68,0.08)", border: "1px solid rgba(239,68,68,0.2)", borderRadius: 8, fontSize: "0.82rem", color: "var(--red)" }}>
                                        {(() => {
                                            const sd = r.swing_details || {};
                                            const momFail = sd.five_day_momentum && sd.five_day_momentum.passed === false;
                                            const maFail = sd.above_ma20 && sd.above_ma20.passed === false;
                                            if (momFail && maFail)
                                                return "⛔ Swing onayı başarısız — 5 günlük momentum negatif ve fiyat 20 günlük ortalamanın altında.";
                                            if (momFail)
                                                return "⛔ Swing onayı başarısız — 5 günlük momentum negatif (son 5 günde fiyat düşmüş).";
                                            if (maFail)
                                                return "⛔ Swing onayı başarısız — Fiyat 20 günlük hareketli ortalamanın altında.";
                                            return "⛔ Swing onayı başarısız — Gerekli teknik kriterler karşılanmadı.";
                                        })()}
                                    </div>
                                    <div style={{ marginTop: 6, fontSize: "0.78rem", color: "var(--text-muted)" }}>
                                        {(() => {
                                            const sd = r.swing_details || {};
                                            const momFail = sd.five_day_momentum && sd.five_day_momentum.passed === false;
                                            const maFail = sd.above_ma20 && sd.above_ma20.passed === false;
                                            if (momFail)
                                                return "💡 Fiyat kısa vadede zayıf. Yukarı momentum oluşmadan swing trade riskli — dip avcılığı yerine trend takibi yap.";
                                            if (maFail)
                                                return "💡 Fiyat orta vadeli trendinin altında. MA20 üzerine çıkması swing trade için onay sinyali olacaktır.";
                                            return "💡 Teknik yapı henüz swing trade için uygun değil. İzleme listesinde tut ve tekrar kontrol et.";
                                        })()}
                                    </div>
                                </>
                            )}
                        </div>
                    )}

                    {/* ── SIGNAL CARD (swing_ready) ────────────────────────────── */}
                    {isSignal && (
                        <div style={{ background: "rgba(34,197,94,0.06)", border: "1px solid rgba(34,197,94,0.25)", borderRadius: 10, padding: "16px 18px", marginTop: 8 }}>
                            <div style={{ fontSize: "0.72rem", color: "var(--green)", fontWeight: 700, letterSpacing: "0.05em", marginBottom: 14 }}>
                                🎯 SİNYAL — Tip {r.swing_type}
                                {r.quality_score != null && (
                                    <span style={{ marginLeft: 10, background: (r.quality_score >= 80) ? "rgba(34,197,94,0.2)" : "rgba(59,130,246,0.2)", padding: "2px 8px", borderRadius: 6, color: (r.quality_score >= 80) ? "var(--green)" : "var(--accent)" }}>
                                        Kalite: {r.quality_score?.toFixed(0)}
                                    </span>
                                )}
                                {r.type_reason && <span style={{ marginLeft: 10, color: "var(--text-muted)", fontWeight: 400 }}>{r.type_reason}</span>}
                            </div>
                            <div style={{ display: "flex", gap: 20, flexWrap: "wrap", marginBottom: 16 }}>
                                {[
                                    { label: "GİRİŞ", value: `$${r.entry_price?.toFixed(2)}`, color: "var(--text-primary)" },
                                    { label: "STOP LOSS", value: `$${r.stop_loss?.toFixed(2) ?? "—"}`, color: "var(--red)" },
                                    { label: "HEDEF 1", value: `$${r.target_1?.toFixed(2) ?? "—"}`, color: "var(--green)" },
                                    { label: "HEDEF 2", value: `$${r.target_2?.toFixed(2) ?? "—"}`, color: "var(--green)" },
                                    { label: "RSI", value: `${r.rsi?.toFixed(1) ?? "—"}`, color: "var(--text-secondary)" },
                                    { label: "VOL SURGE", value: r.volume_surge != null ? `${r.volume_surge.toFixed(2)}x` : "—", color: "var(--purple)" },
                                    { label: "POZİSYON", value: r.position_size != null ? `${r.position_size} hisse` : "—", color: "var(--text-secondary)" },
                                    { label: "HOLDİNG", value: r.hold_days ? `${r.hold_days[0]}–${r.hold_days[1]} gün` : "—", color: "var(--text-secondary)" },
                                ].map(({ label, value, color }) => (
                                    <div key={label}>
                                        <div style={{ fontSize: "0.68rem", color: "var(--text-muted)", fontWeight: 700, marginBottom: 2 }}>{label}</div>
                                        <div style={{ fontSize: "0.9rem", fontWeight: 700, color }}>{value}</div>
                                    </div>
                                ))}
                            </div>
                            {/* OBV + Regime indicators (v3.0) */}
                            <div style={{ display: "flex", gap: 10, flexWrap: "wrap", marginBottom: 12 }}>
                                {r.obv_accumulation && (
                                    <span style={{ fontSize: "0.75rem", background: "rgba(34,197,94,0.12)", color: "var(--green)", padding: "3px 10px", borderRadius: 6, fontWeight: 600 }}>
                                        📊 OBV Accumulation
                                    </span>
                                )}
                                {r.obv_distribution && (
                                    <span style={{ fontSize: "0.75rem", background: "rgba(239,68,68,0.12)", color: "var(--red)", padding: "3px 10px", borderRadius: 6, fontWeight: 600 }}>
                                        📊 OBV Distribution
                                    </span>
                                )}
                                {r.market_regime && r.market_regime !== "BULL" && (
                                    <span style={{
                                        fontSize: "0.75rem",
                                        background: r.market_regime === "BEAR" ? "rgba(239,68,68,0.12)"
                                            : r.market_regime === "UNKNOWN" ? "rgba(148,163,184,0.12)"
                                            : "rgba(234,179,8,0.12)",
                                        color: r.market_regime === "BEAR" ? "var(--red)"
                                            : r.market_regime === "UNKNOWN" ? "var(--text-muted)"
                                            : "var(--yellow)",
                                        padding: "3px 10px", borderRadius: 6, fontWeight: 600,
                                    }}>
                                        {r.market_regime === "BEAR" ? "🐻" : r.market_regime === "UNKNOWN" ? "?" : "⚠️"}{" "}
                                        {r.market_regime === "UNKNOWN" ? "BİLİNMİYOR" : r.market_regime}
                                    </span>
                                )}
                            </div>
                            <button className="btn-primary" style={{ fontSize: "0.82rem", padding: "7px 18px" }}
                                onClick={() => onAdd(r)} disabled={adding}>
                                {adding ? <span className="spinner" style={{ width: 13, height: 13 }} /> : <Plus size={13} />}
                                Takibe Al (PENDING)
                            </button>
                        </div>
                    )}
                </div>
            )}
        </div>
    );
}

// ── Page ──────────────────────────────────────────────────────────────────
export default function LookupPage() {
    const [input, setInput] = useState("");
    const [portfolioValue, setPortfolio] = useState(10000);
    const [loading, setLoading] = useState(false);
    const [results, setResults] = useState<AnalysisResult[]>([]);
    const [msg, setMsg] = useState("");
    const [adding, setAdding] = useState<string | null>(null);
    const [ran, setRan] = useState(false);
    const [scanTime, setScanTime] = useState("");

    const handleLookup = async () => {
        const tickers = input.split(/[\s,]+/).map(t => t.trim().toUpperCase()).filter(Boolean);
        if (!tickers.length) return;
        setLoading(true); setMsg(""); setRan(true); setResults([]);
        try {
            const data = await lookupTickers(tickers, portfolioValue);
            setResults(data.results || []);
            setScanTime(new Date().toLocaleTimeString("tr-TR"));
        } catch {
            setMsg("Lookup başarısız. API sunucusu çalışıyor mu?");
        } finally {
            setLoading(false);
        }
    };

    const handleAdd = async (r: AnalysisResult) => {
        if (!r.data_as_of || r.entry_price == null || r.stop_loss == null || r.target_1 == null) {
            setMsg(`❌ ${r.ticker}: eksik risk verisi (entry/stop/target) — eklenemedi`);
            return;
        }
        setAdding(r.ticker);
        try {
            // Scanner sayfasıyla AYNI korumalı yol: duplicate/cooldown/entry-window
            // kontrolleri burada da geçerli olsun diye ham POST /api/trades yerine
            // /api/scanner/track (add_trade_from_signal) kullanılıyor — 2026-07-22'de
            // Active Positions'ta zaten açık bir ticker'ın burada ikinci kez
            // eklenebildiği (kontrolsüz endpoint) tespit edildi.
            const res = await trackSignal({
                ticker: r.ticker,
                date: r.data_as_of,
                entry_price: r.entry_price,
                stop_loss: r.stop_loss,
                target_1: r.target_1,
                target_2: r.target_2,
                quality_score: r.quality_score ?? 0,
                swing_type: r.swing_type || "A",
                atr: r.atr ?? 0,
                position_size: r.position_size,
                hold_days_max: r.hold_days?.[1],
                target: r.target_1,
            }, portfolioValue);
            if (res?.status === "added") {
                const sz = res.position_size;
                setMsg(`✅ ${r.ticker} PENDING olarak eklendi!${sz ? ` (boyut ${sz} hisse — risk tavanı)` : ""}`);
            } else if (res?.status === "invalid_risk") {
                setMsg(`⚠️ ${r.ticker}: giriş fiyatı stop'un üstünde değil — pozisyon boyutu hesaplanamadı`);
            } else if (res?.status === "duplicate") {
                setMsg(`⏭️ ${r.ticker} zaten takipte (aktif PENDING/OPEN pozisyon var)`);
            } else if (res?.status === "cooldown") {
                setMsg(`🧊 ${r.ticker}: yakın zamanda kapanan trade var (cooldown aktif)`);
            } else if (res?.status === "entry_window_missed") {
                setMsg(`⏱️ ${r.ticker}: ölçülen giriş penceresi (ertesi açılış) geçti`);
            } else {
                setMsg(`❌ ${r.ticker} eklenemedi`);
            }
        } catch {
            setMsg(`❌ ${r.ticker} eklenemedi`);
        } finally {
            setAdding(null);
        }
    };

    // AL diyen kuralı olan hisseler üstte; sonra eski kuralların sinyal verdikleri; sıra aksi halde yazıldığı gibi.
    const buyCount = (r: AnalysisResult) => r.rules?.buys?.length ?? 0;
    const withBuy = results.filter(r => buyCount(r) > 0);
    const ordered = [...results].sort((a, b) => (buyCount(b) - buyCount(a)) || (Number(!!b.swing_ready) - Number(!!a.swing_ready)));

    return (
        <div>
            <h1 className="page-title gradient-text">Hisse Sorgula</h1>
            <p className="page-subtitle">
                Bir hisseyi yazın: gölgedeki 12 kural ve eski kurallar bu hisse için ne diyor, şart şart gösterilir
            </p>

            {/* Input */}
            <div className="glass-card" style={{ padding: 22, marginBottom: 24 }}>
                <div style={{ display: "flex", gap: 12, flexWrap: "wrap", alignItems: "flex-end" }}>
                    <div style={{ flex: 2, minWidth: 220 }}>
                        <label style={{ fontSize: "0.78rem", color: "var(--text-muted)", fontWeight: 600, display: "block", marginBottom: 6 }}>
                            HİSSE KODLARI — virgül veya boşlukla ayırın (her hisse birkaç saniye sürer)
                        </label>
                        <input className="input" value={input} onChange={e => setInput(e.target.value)}
                            onKeyDown={e => e.key === "Enter" && handleLookup()}
                            placeholder="AAPL, VELO, WOLF, FIVN..." />
                    </div>
                    <div style={{ flex: 1, minWidth: 160 }}>
                        <label style={{ fontSize: "0.78rem", color: "var(--text-muted)", fontWeight: 600, display: "block", marginBottom: 6 }}>
                            PORTFÖY DEĞERİ
                        </label>
                        <input className="input" type="number" value={portfolioValue}
                            onChange={e => setPortfolio(+e.target.value)} />
                    </div>
                    <button className="btn-primary" onClick={handleLookup} disabled={loading || !input.trim()}>
                        {loading ? <span className="spinner" style={{ width: 14, height: 14 }} /> : <Zap size={14} />}
                        Kurallara sor
                    </button>
                </div>
            </div>

            {msg && <div style={{ background: "rgba(59,130,246,0.08)", border: "1px solid rgba(59,130,246,0.25)", borderRadius: 10, padding: "10px 16px", marginBottom: 16, fontSize: "0.875rem", color: "var(--accent)" }}>{msg}</div>}

            {/* Özet */}
            {ran && !loading && results.length > 0 && (
                <div style={{ display: "flex", gap: 10, marginBottom: 18, alignItems: "center", flexWrap: "wrap" }}>
                    <span style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>Sorgu saati: {scanTime} · {results.length} hisse</span>
                    {[
                        { label: "En az bir kural AL diyor", count: withBuy.length, color: "var(--green)" },
                        { label: "Hiçbir kural AL demiyor", count: results.length - withBuy.length, color: "var(--text-secondary)" },
                    ].map(({ label, count, color }) => (
                        <span key={label} style={{ padding: "3px 12px", borderRadius: 8, background: "rgba(255,255,255,0.04)", border: "1px solid var(--border)", fontSize: "0.78rem", color }}>
                            {label}: <strong>{count}</strong>
                        </span>
                    ))}
                </div>
            )}

            {/* Her hisse: önce 12 kuralın kararı, altında eski kuralların ayrıntılı analizi */}
            {ordered.map(r => (
                <div key={r.ticker} style={{ marginBottom: 26 }}>
                    {r.rules && <RuleVerdicts v={r.rules} />}
                    <div style={{ fontSize: "0.75rem", fontWeight: 700, color: "var(--text-muted)", margin: "10px 2px 6px" }}>
                        {r.ticker} · eski kuralların (kalite puanı, kontrol hesabı) ayrıntılı analizi
                    </div>
                    {r.status === "error" ? (
                        <div style={{ background: "rgba(245,158,11,0.08)", border: "1px solid rgba(245,158,11,0.3)", borderRadius: 10, padding: "12px 16px", fontSize: "0.85rem", color: "var(--yellow)" }}>
                            ⚠️ {r.message}
                        </div>
                    ) : (
                        <ResultCard r={r} onAdd={handleAdd} adding={adding === r.ticker} />
                    )}
                </div>
            ))}

            {!ran && (
                <div className="glass-card" style={{ padding: 60, textAlign: "center" }}>
                    <Zap size={52} style={{ color: "var(--accent)", opacity: 0.4, marginBottom: 16 }} />
                    <div style={{ color: "var(--text-secondary)", fontWeight: 600, marginBottom: 8 }}>Duyduğunuz bir hisseyi kurallara sorun</div>
                    <div style={{ color: "var(--text-muted)", fontSize: "0.875rem", maxWidth: 560, margin: "0 auto", lineHeight: 1.6 }}>
                        Herhangi bir ABD hissesinin kodunu yazın. Her kural için &quot;AL&quot; mı &quot;almaz&quot; mı, hangi şart tuttu hangisi tutmadı,
                        alırsa stop ve satış kuralı ne olur görürsünüz. Sorgu kayıt yazmaz, işlem açmaz.
                    </div>
                </div>
            )}
        </div>
    );
}
