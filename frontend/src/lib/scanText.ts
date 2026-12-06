/**
 * Gece taramasının sonuçlarını düz Türkçeye çeviren ortak metinler (Ana Sayfa, Tarama Ayrıntısı, Midas Emirleri).
 * Akıbet kodları: api/auto_scan.py (_auto_track_grw, _auto_track_thr, _wide_outcomes).
 */
import type { GrowthNote } from "@/lib/api";

export type Tone = { text: string; color: string };

/** Ana kural kırılımının akıbeti. */
export const OUTCOME: Record<string, Tone> = {
    ADDED: { text: "alındı", color: "var(--green)" },
    NOT_BULL: { text: "piyasa şartı yok → alınmadı", color: "var(--yellow)" },
    GROWTH_FAIL: { text: "büyüme şartı yok", color: "var(--text-muted)" },
    NO_GROWTH_DATA: { text: "büyüme verisi yok", color: "var(--text-muted)" },
    TICKER_BUSY: { text: "zaten elde", color: "var(--text-muted)" },
    NO_CASH: { text: "nakit yetmedi", color: "var(--text-muted)" },
    NO_STOP_DISTANCE: { text: "stop hesaplanamadı", color: "var(--text-muted)" },
    ENTRY_WINDOW: { text: "giriş saati geçti", color: "var(--red)" },
    NOT_CREATED: { text: "kayıt açılamadı", color: "var(--red)" },
    DEFERRED: { text: "ertelendi, yeniden denenecek", color: "var(--yellow)" },
};

export const WIDE_KIND: Record<string, string> = { SML: "küçük şirket kırılımı", THR: "hacimli sıçrama" };

/** Ana kural dışı isabetin (sıçrama / küçük şirket) akıbeti. */
export const WIDE_OUTCOME: Record<string, Tone> = {
    ADDED: { text: "sıçrama hesabına alındı", color: "var(--green)" },
    NOT_BULL: { text: "büyüme tutuyor · piyasa şartı yok → alınmadı", color: "var(--yellow)" },
    TICKER_BUSY: { text: "zaten elde", color: "var(--text-muted)" },
    NO_CASH: { text: "nakit yetmedi", color: "var(--text-muted)" },
    NO_STOP_DISTANCE: { text: "stop hesaplanamadı", color: "var(--text-muted)" },
    ENTRY_WINDOW: { text: "giriş saati geçti", color: "var(--red)" },
    NOT_CREATED: { text: "kayıt açılamadı", color: "var(--red)" },
    GROWTH_OK: { text: "büyüme tutuyor (yalnız izleme)", color: "var(--green)" },
    GROWTH_FAIL: { text: "büyüme şartı yok", color: "var(--text-muted)" },
    NO_GROWTH_DATA: { text: "büyüme verisi yok", color: "var(--text-muted)" },
    UNKNOWN: { text: "büyüme bilgisi alınamadı", color: "var(--text-muted)" },
};

/** 1.2 mlr / 35 mln / 420 bin (para ya da adet; işaret korunur). */
export function shortNum(v: number): string {
    const a = Math.abs(v), s = v < 0 ? "−" : "";
    if (a >= 1e9) return `${s}${(a / 1e9).toFixed(a >= 1e10 ? 0 : 1)} mlr`;
    if (a >= 1e6) return `${s}${(a / 1e6).toFixed(a >= 1e7 ? 0 : 1)} mln`;
    if (a >= 1e3) return `${s}${(a / 1e3).toFixed(0)} bin`;
    return `${s}${a.toFixed(0)}`;
}

/** Büyüme şartının düz anlatımı: "satış +%41.5 · net sonuç 1.0 mln → 3.0 mln $". Not yoksa null. */
export function growthText(g?: GrowthNote | null): string | null {
    if (!g) return null;
    if (g.known === false) return "büyüme verisi yok ya da eski (SEC)";
    const parts: string[] = [];
    if (g.sales_growth_pct != null) parts.push(`satış ${g.sales_growth_pct >= 0 ? "+" : "−"}%${Math.abs(g.sales_growth_pct).toFixed(1)}`);
    if (g.ni != null && g.ni_prev != null) parts.push(`net sonuç ${shortNum(g.ni_prev)} → ${shortNum(g.ni)} $`);
    if (g.quarter_end) parts.push(`çeyrek sonu ${g.quarter_end}`);
    return parts.length ? parts.join(" · ") : (g.ok ? "büyüme şartı tutuyor" : "büyüme şartı tutmuyor");
}
