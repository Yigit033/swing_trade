"use client";
/**
 * TARAMA AYRINTISI — ana kuralın (büyüme + kırılım) ve sıçrama hesabının gece taraması, aday aday.
 * Finviz ön elemesinden gelen her hisse hangi adımda kaldı, sinyal verenler neden alındı / alınmadı.
 * Kaynak: GET /api/regime/scan-detail (api/grw_scan_log; son 10 seansın aday kaydı). Yalnız okur.
 */
import { Suspense, useEffect, useMemo, useState } from "react";
import { useSearchParams } from "next/navigation";
import { getScanDetail, type ScanDetail, type ScanRow, type ScanStep } from "@/lib/api";
import { OUTCOME, WIDE_OUTCOME, growthText, shortNum } from "@/lib/scanText";
import { ListChecks, RefreshCw } from "lucide-react";

type Limits = ScanDetail["limits"];

const usd = (v?: number | null) => (v == null ? "—" : `$${v.toFixed(2)}`);
const signed = (v?: number | null, d = 1) => (v == null ? "—" : `${v >= 0 ? "+" : "−"}%${Math.abs(v).toFixed(d)}`);
const dayTr = (iso?: string | null) => (iso ? new Date(iso + "T12:00:00").toLocaleDateString("tr-TR", { day: "numeric", month: "short", weekday: "short" }) : "—");
const when = (iso?: string) => {
    const d = iso ? new Date(iso) : null;
    return !d || Number.isNaN(d.getTime()) ? "" : d.toLocaleString("tr-TR", { timeZone: "Europe/Istanbul", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }) + " (TR)";
};

const KIND: Record<string, string> = {
    HIT: "Ana kural: sakinleşme sonrası hacimli kırılım",
    THR: "Sıçrama: bir günde büyük yükseliş, çok yüksek hacim",
    SML: "Küçük şirkette kırılım (yalnız izleme)",
};

/** Elenen adayın gruplandığı neden kodu (süzgeç düğmeleri bu kodla çalışır). */
function reasonKey(r: ScanRow): string {
    if (r.step === "NO_SIGNAL") return ["NO_SQUEEZE", "NO_BREAKOUT", "RED_DAY", "BELOW_MA50", "LOW_VOLUME"].includes(r.why ?? "") ? r.why! : "NO_CALC";
    return r.step;
}

function reasonLabel(key: string, L: Limits): string {
    switch (key) {
        case "NO_SQUEEZE": return "Öncesinde sakinleşme yok";
        case "NO_BREAKOUT": return `Kapanış önceki ${L.lookback} seansın zirvesini aşmadı`;
        case "RED_DAY": return "Günü ekside kapattı";
        case "BELOW_MA50": return "50 günlük ortalamanın altında";
        case "LOW_VOLUME": return "Kırılım var ama hacim zayıf";
        case "NO_CALC": return "Hesaplanamadı (geçmiş veri eksik)";
        case "NOT_IN_POOL": return "Sinyal var, şirket yeterince büyük / likit değil";
        case "STALE": return "Son fiyat bu seansın değil";
        case "NO_BARS": return "Fiyat verisi gelmedi ya da geçmişi kısa";
        default: return key;
    }
}

/** Satırın rakamlı açıklaması: şart neydi, hisse neredeydi. */
function reasonDetail(r: ScanRow, L: Limits): string {
    const key = reasonKey(r);
    if (key === "NO_SQUEEZE") return r.sq != null
        ? `Son günlerdeki oynaklık normalinin %${(100 * r.sq).toFixed(0)}'i. Şart: %${(100 * L.squeeze).toFixed(0)}'in altına inmiş olmalı.`
        : "Oynaklık normaline göre daralmamış.";
    if (key === "NO_BREAKOUT") return `Kapanış ${usd(r.close)}, aşılması gereken seviye ${usd(r.lvl)}.`;
    if (key === "RED_DAY") return `Gün ${signed(r.chg)}. Kırılım günü artıda kapanmalı.`;
    if (key === "BELOW_MA50") return "Kapanış 50 günlük ortalamanın üstünde olmalı.";
    if (key === "LOW_VOLUME") return `Hacim normalin ${r.rvol?.toFixed(1) ?? "?"} katı. Şart: en az ${L.rvol} kat.`;
    if (key === "NOT_IN_POOL") {
        const sig = r.sig === "THR" ? "Sıçrama verdi" : "Kırılım verdi";
        const dv = r.big ? L.dv20_min : L.small_dv20_min;
        if (r.why === "PRICE") return `${sig}; fiyat ${L.price_min} $ altında.`;
        if (r.why === "AVG_VOLUME") return `${sig}; günde ortalama ${shortNum(L.avgvol_min)} adetten az işlem görüyor.`;
        if (r.why === "DOLLAR_VOLUME") return `${sig}; günlük işlem tutarı ${r.dv20 != null ? shortNum(r.dv20) + " $" : "düşük"}. Şart: ${shortNum(dv)} $ üstü.`;
        return `${sig}; şirket değeri kuralın aradığı aralıkta değil.`;
    }
    if (key === "STALE") return `Son gelen fiyat ${r.last_bar ?? "eski"} tarihli; bu seans için karar verilmedi.`;
    if (key === "NO_BARS") return "Veri sağlayıcıdan fiyat gelmedi ya da hisse 55 seanstan yeni.";
    return "Kırılım hesabı için yeterli geçmiş yok.";
}

function Funnel({ d }: { d: ScanDetail }) {
    const s = d.scan, c = d.counts;
    const total = d.rows.length;
    const priced = total - (c.NO_BARS ?? 0) - (c.STALE ?? 0);
    const signals = (c.HIT ?? 0) + (c.THR ?? 0) + (c.SML ?? 0) + (c.NOT_IN_POOL ?? 0);
    const bought = [...(s.tickers ?? []), ...(s.wide ?? [])].filter((t) => t.outcome === "ADDED").length;
    const steps: [string, string, string][] = d.has_detail ? [
        ["1. Ön eleme (Finviz)", `${total}`, `fiyatı 10 $ üstü, günde 300 bin adetten çok işlem gören, 50 günlük ortalamasının üstünde olan hisseler${s.late_universe ? "" : ", o gün 20 günün zirvesine çıkıp artıda kapatanlar"} (${s.candidates ?? 0} büyük şirket + ${s.small_candidates ?? 0} küçük şirket)`],
        ["2. Fiyat verisi güncel", `${priced}`, `${(c.NO_BARS ?? 0) + (c.STALE ?? 0)} hissenin verisi gelmedi ya da eskiydi`],
        ["3. Kırılım ya da sıçrama verdi", `${signals}`, `${c.NO_SIGNAL ?? 0} hisse şartları tutturamadı (aşağıdaki tablo)`],
        ["4. Yeterince büyük ve likit", `${(c.HIT ?? 0) + (c.THR ?? 0) + (c.SML ?? 0)}`, `ana kural ${c.HIT ?? 0} · sıçrama ${c.THR ?? 0} · küçük şirket ${c.SML ?? 0}`],
        ["5. Piyasa şartı", s.regime ? (s.regime === d.limits.buy_regime ? "tutuyor" : "tutmuyor") : "—", s.regime ? `SPY durumu ${s.regime}; alım yalnız ${d.limits.buy_regime} iken` : "kırılım olmadığı için bakılmadı"],
        ["6. Alındı", `${bought}`, "büyüme şartı da tutan ve nakdi yeten hisseler (sanal hesaplar)"],
    ] : [
        ["Ön eleme (Finviz)", `${s.candidates ?? "—"}`, "büyük şirket adayı"],
        ["Kırılım veren", `${s.hits ?? 0}`, "ana kural"],
        ["Piyasa şartı", s.regime ?? "—", `alım yalnız ${d.limits.buy_regime} iken`],
        ["Alındı", `${bought}`, "sanal hesaplar"],
    ];
    return (
        <div className="glass-card" style={{ padding: "14px 20px" }}>
            <strong>Huni: {dayTr(d.asof)} seansı</strong>
            <span style={{ color: "var(--text-muted)", fontSize: "0.75rem" }}> · tarandı {when(s.finished_at)}</span>
            {(s.error || s.deferred) && (
                <div style={{ color: "var(--yellow)", fontSize: "0.8rem", marginTop: 6 }}>
                    {s.error ? `Tarama hata verdi: ${s.error}` : `Tarama tamamlanamadı (${s.deferred}); bir sonraki koşuda yeniden denenir.`}
                </div>
            )}
            {s.late_universe && (
                <div style={{ color: "var(--text-muted)", fontSize: "0.75rem", marginTop: 6 }}>
                    Bu tarama ertesi gün koştu. Finviz&apos;in &quot;bugün zirve&quot; ve &quot;bugün artıda&quot; süzgeçleri o güne kaydığı için kullanılmadı; aday listesi normalden geniş, kırılım yine o seansın fiyatlarıyla arandı.
                </div>
            )}
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(190px, 1fr))", gap: 10, marginTop: 10 }}>
                {steps.map(([title, value, note]) => (
                    <div key={title} style={{ borderLeft: "2px solid var(--border)", paddingLeft: 10 }}>
                        <div style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>{title}</div>
                        <div style={{ fontSize: "1.2rem", fontWeight: 700 }}>{value}</div>
                        <div style={{ fontSize: "0.72rem", color: "var(--text-secondary)", lineHeight: 1.4 }}>{note}</div>
                    </div>
                ))}
            </div>
        </div>
    );
}

/** Sinyal veren hisseler: ne buldu, neden alındı / alınmadı, alındıysa kaç adet ve stop nerede. */
function Signals({ rows, L }: { rows: ScanRow[]; L: Limits }) {
    if (rows.length === 0) {
        return <div className="glass-card" style={{ padding: "14px 20px", color: "var(--text-muted)", fontSize: "0.85rem" }}>
            Bu seansta sinyal veren hisse yok. Bu da bir sonuç: kural seçicidir, çoğu gece 0–3 hisse çıkar.
        </div>;
    }
    return (
        <div className="glass-card" style={{ padding: "14px 20px" }}>
            <strong>Sinyal veren hisseler ({rows.length})</strong>
            <div style={{ overflowX: "auto", marginTop: 8 }}>
                <table className="data-table" style={{ fontSize: "0.78rem", width: "100%" }}>
                    <thead><tr>
                        <th>Hisse</th><th>Ne buldu</th><th>Kapanış</th><th>Son 12 ay</th><th>Büyüme (şart: satış en az +%25, net sonuç geçen yıldan iyi)</th>
                        <th>Sonuç</th><th>Alış planı</th>
                    </tr></thead>
                    <tbody>
                        {rows.map((r) => {
                            const o = (r.step === "HIT" ? OUTCOME : WIDE_OUTCOME)[r.outcome ?? ""] ?? { text: r.outcome ?? "—", color: "var(--text-muted)" };
                            const g = growthText(r.growth);
                            const stop = r.est_stop ?? (r.low != null && r.close != null ? Math.max(r.low, (1 - L.max_stop) * r.close) : null);
                            return (
                                <tr key={`${r.step}-${r.t}`}>
                                    <td><b>{r.t}</b><div style={{ color: "var(--text-muted)", fontSize: "0.7rem" }}>{shortNum(r.cap)} $</div></td>
                                    <td>{KIND[r.step]}</td>
                                    <td>{usd(r.close)}<div style={{ color: "var(--text-muted)", fontSize: "0.7rem" }}>gün {signed(r.chg)}</div></td>
                                    <td>{r.ret_12m != null ? signed(100 * r.ret_12m, 0) : "—"}</td>
                                    <td>
                                        {g == null ? <span style={{ color: "var(--text-muted)" }}>bakılmadı</span> : (
                                            <span style={{ color: r.growth?.ok ? "var(--green)" : "var(--text-secondary)" }}>
                                                {r.growth?.ok ? "✓ " : r.growth?.known === false ? "? " : "✗ "}{g}
                                            </span>
                                        )}
                                    </td>
                                    <td style={{ color: o.color, fontWeight: 600 }}>{o.text}</td>
                                    <td>
                                        {r.step === "SML" ? <span style={{ color: "var(--text-muted)" }}>alınmaz (yalnız gölgede izlenir)</span>
                                            : r.outcome === "ADDED" ? <>Ertesi açılışta {r.shares ?? "?"} adet · stop ~{usd(stop)}</>
                                            : stop != null ? <span style={{ color: "var(--text-muted)" }}>alınsaydı: ertesi açılış, stop ~{usd(stop)}</span>
                                            : "—"}
                                    </td>
                                </tr>
                            );
                        })}
                    </tbody>
                </table>
            </div>
            <div style={{ fontSize: "0.72rem", color: "var(--text-muted)", marginTop: 8, lineHeight: 1.5 }}>
                Stop = kırılım gününün dibi; alış fiyatının en çok %{(100 * L.max_stop).toFixed(0)} altı. Satış: kapanış {L.sma} günlük ortalamanın altına inince ertesi açılışta.
                Alınan hisselerin emri Midas Emirleri sayfasında.
            </div>
        </div>
    );
}

function Rejected({ rows, L }: { rows: ScanRow[]; L: Limits }) {
    const [filter, setFilter] = useState<string>("ALL");
    const [q, setQ] = useState("");
    const groups = useMemo(() => {
        const m = new Map<string, number>();
        rows.forEach((r) => m.set(reasonKey(r), (m.get(reasonKey(r)) ?? 0) + 1));
        return [...m.entries()].sort((a, b) => b[1] - a[1]);
    }, [rows]);
    const shown = rows.filter((r) => (filter === "ALL" || reasonKey(r) === filter) && (!q || r.t.includes(q.trim().toUpperCase())));
    const chip = (key: string, label: string, n: number) => (
        <button key={key} onClick={() => setFilter(key)} className="btn-secondary"
            style={{ fontSize: "0.72rem", padding: "4px 10px", opacity: filter === key ? 1 : 0.6, fontWeight: filter === key ? 700 : 400 }}>
            {label} ({n})
        </button>
    );
    return (
        <div className="glass-card" style={{ padding: "14px 20px" }}>
            <strong>Elenen adaylar ({rows.length})</strong>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6, margin: "8px 0", alignItems: "center" }}>
                {chip("ALL", "Hepsi", rows.length)}
                {groups.map(([k, n]) => chip(k, reasonLabel(k, L), n))}
                <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Hisse ara (ör. NVDA)"
                    style={{ marginLeft: "auto", padding: "4px 10px", fontSize: "0.78rem", background: "transparent", color: "inherit", border: "1px solid var(--border)", borderRadius: 6 }} />
            </div>
            <div style={{ overflowX: "auto", maxHeight: 560, overflowY: "auto" }}>
                <table className="data-table" style={{ fontSize: "0.78rem", width: "100%" }}>
                    <thead><tr><th>Hisse</th><th>Şirket değeri</th><th>Kapanış</th><th>Gün</th><th>Nerede kaldı</th><th>Rakamlar</th></tr></thead>
                    <tbody>
                        {shown.map((r) => (
                            <tr key={r.t}>
                                <td><b>{r.t}</b></td>
                                <td>{shortNum(r.cap)} ${!r.big && <span style={{ color: "var(--text-muted)" }}> · küçük</span>}</td>
                                <td>{usd(r.close)}</td>
                                <td>{signed(r.chg)}</td>
                                <td>{reasonLabel(reasonKey(r), L)}</td>
                                <td style={{ color: "var(--text-secondary)" }}>{reasonDetail(r, L)}</td>
                            </tr>
                        ))}
                        {shown.length === 0 && <tr><td colSpan={6} style={{ color: "var(--text-muted)" }}>Bu süzgeçte hisse yok.</td></tr>}
                    </tbody>
                </table>
            </div>
            <div style={{ fontSize: "0.72rem", color: "var(--text-muted)", marginTop: 8, lineHeight: 1.5 }}>
                Şartlar sırayla denenir ve ilk tutmayan yazılır: sakinleşme → zirveyi aşma → artıda kapanış → 50 günlük ortalamanın üstü → hacim.
                &quot;Küçük&quot; = şirket değeri {shortNum(L.cap_min)} $ altı; ana kural bunları almaz, yalnız sıçrama ve küçük şirket kuralı bakar.
            </div>
        </div>
    );
}

function ScansInner() {
    const params = useSearchParams();
    const [asof, setAsof] = useState<string | undefined>(params.get("asof") ?? undefined);
    const [data, setData] = useState<ScanDetail | null>(null);
    const [error, setError] = useState("");
    const [loading, setLoading] = useState(true);
    const load = async (day?: string) => {
        setLoading(true);
        setError("");
        try {
            setData(await getScanDetail(day));
        } catch (e: unknown) {
            const ax = e as { response?: { status?: number; data?: { detail?: string } }; message?: string };
            setError(ax?.response?.status === 401 ? "Tarama ayrıntısını görmek için giriş yapın." : (ax?.response?.data?.detail || ax?.message || "Tarama ayrıntısı alınamadı"));
        } finally {
            setLoading(false);
        }
    };
    useEffect(() => { void load(asof); }, [asof]);

    // Ayrıntısı tutulmamış seans: sinyal verenler yine tarama kaydından gösterilir.
    const signals: ScanRow[] = useMemo(() => {
        if (!data) return [];
        if (data.has_detail) return data.rows.filter((r) => ["HIT", "THR", "SML"].includes(r.step));
        const s = data.scan;
        return [
            ...(s.tickers ?? []).map((t) => ({ t: t.ticker, cap: t.cap ?? 0, big: true, step: "HIT" as ScanStep, close: t.close, low: t.low, ret_12m: t.ret_12m, outcome: t.outcome, growth: t.growth, shares: t.shares, est_stop: t.est_stop })),
            ...(s.wide ?? []).map((w) => ({ t: w.ticker, cap: w.cap ?? 0, big: (w.cap ?? 0) >= data.limits.cap_min, step: w.kind as ScanStep, close: w.close, low: w.low, ret_12m: w.ret_12m, outcome: w.outcome, growth: w.growth })),
        ];
    }, [data]);
    const rejected = useMemo(() => (data?.rows ?? []).filter((r) => !["HIT", "THR", "SML"].includes(r.step)), [data]);

    return (
        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 12 }}>
                <div>
                    <h1 style={{ display: "flex", alignItems: "center", gap: 8, margin: 0 }}><ListChecks size={22} /> Tarama Ayrıntısı</h1>
                    <p style={{ color: "var(--text-muted)", margin: "6px 0 0", fontSize: 13, maxWidth: 860 }}>
                        Ana kuralın ve sıçrama hesabının gece taraması, hisse hisse: kaç aday geldi, hangisi hangi şartta kaldı,
                        sinyal verenler neden alındı ya da alınmadı. Gölgedeki diğer kuralların buldukları Gölge Sinyaller sayfasında.
                    </p>
                </div>
                <button className="btn-secondary" onClick={() => void load(asof)}><RefreshCw size={15} style={{ marginRight: 6 }} /> Yenile</button>
            </div>

            {data && data.sessions.length > 0 && (
                <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                    {data.sessions.map((s) => (
                        <button key={s.asof} onClick={() => setAsof(s.asof)} className="btn-secondary"
                            title={s.detail ? "Aday aday kayıt var" : "Yalnız huni ve sinyal verenler (aday kaydı tutulmamış)"}
                            style={{ fontSize: "0.75rem", padding: "4px 10px", fontWeight: s.asof === data.asof ? 700 : 400, opacity: s.asof === data.asof ? 1 : s.detail ? 0.75 : 0.45 }}>
                            {dayTr(s.asof)}
                        </button>
                    ))}
                </div>
            )}

            {loading && <div className="glass-card" style={{ padding: 20 }}>Tarama kaydı okunuyor…</div>}
            {error && <div className="glass-card" style={{ padding: 20, color: "var(--danger)" }}>{error}</div>}
            {!loading && !error && data && !data.asof && (
                <div className="glass-card" style={{ padding: 20, color: "var(--text-muted)" }}>Tarama kaydı henüz yok. İlk kayıt bir sonraki gece taramasında oluşur.</div>
            )}
            {!loading && !error && data && data.asof && (
                <>
                    <Funnel d={data} />
                    <Signals rows={signals} L={data.limits} />
                    {data.has_detail ? <Rejected rows={rejected} L={data.limits} /> : (
                        <div className="glass-card" style={{ padding: "14px 20px", color: "var(--text-muted)", fontSize: "0.85rem" }}>
                            Bu seansın aday aday kaydı yok: kayıt 6 Aralık 2026&apos;da eklendi ve o tarihten sonraki gece taramalarında tutuluyor (son 10 seans saklanır).
                            Yukarıdaki huni ve sinyal veren hisseler bu seans için de doğru.
                        </div>
                    )}
                </>
            )}
        </div>
    );
}

export default function ScansPage() {
    return (
        <Suspense fallback={<div className="glass-card" style={{ padding: 20 }}>Yükleniyor…</div>}>
            <ScansInner />
        </Suspense>
    );
}
