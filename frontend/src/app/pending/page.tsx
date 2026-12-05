"use client";
import { useState, useEffect } from "react";
import { getPending, checkPending, confirmTrade, getCurrentRegime } from "@/lib/api";
import type { Trade, RegimeData } from "@/lib/api";
import { RefreshCw, CheckCircle, Clock } from "lucide-react";
import { StrategyBadge } from "@/components/StrategyBadge";

/** Ana kural ve sıçrama hesabı: hedef yok, satış 50 günlük ortalamaya bağlı (paper_trading/storage.TREND_HOLD). */
const isTrendHold = (t: Trade) => ["GRW", "THR"].includes(String(t.strategy || "").toUpperCase());
const RULE_NAME: Record<string, string> = { GRW: "Ana kural", THR: "Sıçrama hesabı", H6S: "Eski ana kural (H6S)" };
const usd = (v?: number | null) => (v != null && v > 0 ? `$${v.toFixed(2)}` : "—");

export default function PendingPage() {
    const [pending, setPending] = useState<Trade[]>([]);
    const [loading, setLoading] = useState(true);
    const [checking, setChecking] = useState(false);
    const [confirming, setConfirming] = useState<number | null>(null);
    const [msg, setMsg] = useState("");
    const [regime, setRegime] = useState<RegimeData | null>(null);

    const load = () => {
        setLoading(true);
        getPending().then(d => setPending(d.pending || [])).finally(() => setLoading(false));
    };

    // Auto-check pending trades on page load (gap filter + confirm/reject)
    useEffect(() => {
        let cancelled = false;
        (async () => {
            setChecking(true);
            try {
                const res = await checkPending();
                if (!cancelled) {
                    const count = res.confirmed?.length || 0;
                    if (count > 0) setMsg(`✅ Sayfa açılırken kontrol edildi: ${count} bekleyen alım işlendi`);
                }
            } catch { /* silent — will still load list below */ }
            finally { if (!cancelled) setChecking(false); }
            // Fetch regime in parallel
            getCurrentRegime().then(r => { if (!cancelled) setRegime(r); }).catch(() => {});
            // Always reload the (now-updated) list
            if (!cancelled) load();
        })();
        return () => { cancelled = true; };
    }, []);

    const handleCheck = async () => {
        setChecking(true);
        try {
            const res = await checkPending();
            setMsg(`✅ Kontrol edildi: ${res.confirmed?.length || 0} alım açıldı`);
            load();
        } catch { setMsg("Kontrol yapılamadı; biraz sonra yeniden deneyin."); }
        finally { setChecking(false); }
    };

    const handleConfirm = async (id: number, ticker: string) => {
        setConfirming(id);
        try {
            await confirmTrade(id);
            setMsg(`✅ ${ticker} elle açıldı; Sanal İşlemler sayfasında eldeki hisselerde.`);
            load();
        } catch { setMsg(`${ticker} açılamadı; biraz sonra yeniden deneyin.`); }
        finally { setConfirming(null); }
    };

    return (
        <div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 24 }}>
                <div>
                    <h1 className="page-title gradient-text">Bekleyen Alımlar</h1>
                    <p className="page-subtitle">Kararı verilmiş, sıradaki açılışı bekleyen alımlar (üç sanal hesap)</p>
                </div>
                <button className="btn-secondary" onClick={handleCheck} disabled={checking}
                    title="Alış günü gelmiş olanları o günün açılış fiyatıyla açar. Gece taraması bunu zaten kendiliğinden yapar.">
                    {checking ? <span className="spinner" style={{ width: 14, height: 14 }} /> : <RefreshCw size={14} />}
                    Şimdi kontrol et
                </button>
            </div>

            {msg && (
                <div style={{ background: "rgba(59,130,246,0.08)", border: "1px solid rgba(59,130,246,0.25)", borderRadius: 10, padding: "10px 16px", marginBottom: 16, fontSize: "0.875rem", color: "var(--accent)" }}>
                    {msg}
                </div>
            )}

            {regime && regime.regime === "UNKNOWN" && (
                <div style={{ background: "rgba(148,163,184,0.08)", border: "1px solid rgba(148,163,184,0.25)", borderRadius: 10, padding: "10px 16px", marginBottom: 16, fontSize: "0.8rem", color: "var(--text-muted)" }}>
                    Piyasa durumu şu an okunamadı; bekleyen alımlar bundan etkilenmez, kararları tarama gecesi verildi.
                </div>
            )}

            <div style={{ background: "rgba(245,158,11,0.05)", border: "1px solid rgba(245,158,11,0.2)", borderRadius: 10, padding: "12px 16px", marginBottom: 20, fontSize: "0.8rem", color: "var(--text-secondary)", display: "flex", gap: 8, lineHeight: 1.6 }}>
                <Clock size={14} style={{ marginTop: 3, flexShrink: 0, color: "var(--yellow)" }} />
                <span>
                    Gece taraması bir alım kararı verince hisse burada bekler ve <strong>sıradaki ABD seansının açılış fiyatıyla</strong> alınır
                    (hafta sonu ya da tatilse ilk açık seans). Açılış fiyatı kesinleşince stop da kesinleşir ve hisse Sanal İşlemler sayfasında eldeki hisselere geçer.
                    Midas&apos;ta ne yapacağınız <a href="/orders" style={{ color: "var(--accent)", fontWeight: 600 }}>Midas Emirleri</a> sayfasında adet ve stopla yazar.
                    Hiçbir şeye basmanız gerekmez; bu sayfa yalnız bilgi içindir.
                </span>
            </div>

            <div className="glass-card" style={{ overflow: "hidden" }}>
                {loading ? (
                    <div style={{ padding: 48, textAlign: "center" }}><span className="spinner" /></div>
                ) : pending.length === 0 ? (
                    <div style={{ padding: 60, textAlign: "center" }}>
                        <CheckCircle size={48} style={{ color: "var(--green)", marginBottom: 16, opacity: 0.6 }} />
                        <div style={{ color: "var(--text-secondary)", fontWeight: 600, marginBottom: 8 }}>Bekleyen alım yok</div>
                        <div style={{ color: "var(--text-muted)", fontSize: "0.875rem", maxWidth: 520, margin: "0 auto", lineHeight: 1.6 }}>
                            Gece taraması bir alım kararı verirse burada görünür. Ana kural ve sıçrama hesabı yalnız piyasa yükselişteyken alır;
                            taramanın ne bulduğu ana sayfadaki &quot;Ana kural ne buldu?&quot; kartında.
                        </div>
                    </div>
                ) : (
                    <div style={{ overflowX: "auto" }}>
                        <table className="data-table">
                            <thead>
                                <tr>
                                    <th>Hisse</th><th>Hesap</th><th>Sinyal kapanışı</th><th>Stop (tahmini)</th>
                                    <th>Satış kuralı</th><th>Ne zaman alınır</th><th>Elle aç</th>
                                </tr>
                            </thead>
                            <tbody>
                                {pending.map(t => {
                                    const trend = isTrendHold(t);
                                    const code = String(t.strategy || "").toUpperCase();
                                    return (
                                    <tr key={t.id} style={{ verticalAlign: "top" }}>
                                        <td>
                                            <strong style={{ color: "var(--accent)" }}>{t.ticker}</strong><StrategyBadge strategy={t.strategy} />
                                            <div style={{ color: "var(--text-muted)", fontSize: "0.72rem" }}>{t.position_size} adet</div>
                                        </td>
                                        <td style={{ fontSize: "0.8rem" }}>
                                            {RULE_NAME[code] ?? "Eski kurallar"}
                                            {!trend && t.quality_score > 0 && <div style={{ color: "var(--text-muted)", fontSize: "0.72rem" }}>kalite puanı {t.quality_score.toFixed(0)}</div>}
                                        </td>
                                        <td style={{ fontWeight: 600 }}>{usd(t.signal_price ?? t.entry_price)}</td>
                                        <td style={{ color: "var(--red)", fontSize: "0.8rem" }}>
                                            {usd(t.stop_loss)}
                                            {trend && (t.initial_stop ?? 0) > 0 && (
                                                <div style={{ color: "var(--text-muted)", fontSize: "0.72rem" }}>açılış {usd(t.initial_stop)} ya da altındaysa alınmaz</div>
                                            )}
                                        </td>
                                        <td style={{ fontSize: "0.8rem", maxWidth: 260 }}>
                                            {trend
                                                ? "Hedef yok. Kapanış 50 günlük ortalamanın altına inince ertesi açılışta satılır."
                                                : <>Hedef <span style={{ color: "var(--green)" }}>{usd(t.target)}</span>{(t.target_2 ?? 0) > 0 ? <> ve {usd(t.target_2)}</> : null}; en çok {t.max_hold_days} gün.</>}
                                        </td>
                                        <td style={{ fontSize: "0.8rem" }}>
                                            {t.expected_entry_label ? (
                                                <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                                                    <span style={{ display: "flex", alignItems: "center", gap: 5, color: "var(--yellow)", fontWeight: 600 }}>
                                                        <Clock size={12} /> {t.expected_entry_label} açılışı
                                                    </span>
                                                    {t.pending_note && (
                                                        <span style={{ color: "var(--text-muted)", fontSize: "0.68rem", lineHeight: 1.3 }}>
                                                            {t.pending_note}
                                                        </span>
                                                    )}
                                                </div>
                                            ) : (
                                                <span style={{ color: "var(--text-muted)" }}>sinyal {String(t.entry_date).slice(0, 10)} · sıradaki açılış</span>
                                            )}
                                        </td>
                                        <td>
                                            <button className="btn-secondary" style={{ fontSize: "0.78rem", padding: "5px 12px" }}
                                                title="Açılışı beklemeden şimdi açar. Kural açılış fiyatıyla alır; bu düğme yalnız özel durumlar içindir."
                                                onClick={() => handleConfirm(t.id, t.ticker)}
                                                disabled={confirming === t.id}>
                                                {confirming === t.id ? <span className="spinner" style={{ width: 12, height: 12 }} /> : <CheckCircle size={12} />}
                                                Elle aç
                                            </button>
                                        </td>
                                    </tr>
                                    );
                                })}
                            </tbody>
                        </table>
                    </div>
                )}
            </div>
        </div>
    );
}
