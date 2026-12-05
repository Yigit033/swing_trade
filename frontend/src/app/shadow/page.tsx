"use client";
/**
 * GÖLGE SİNYALLER — H4 (içeriden alım), H5 (bilanço sürprizi), H6/H6S/H6SR (VCE), MOM (lider rotasyonu),
 * GRW (büyüme + kırılım) ileri testi.
 *
 * Gerçek para YOK; ana ürünün paper işlemlerinden ayrı defter. Kurallar ve terfi kapısı
 * sonuç görülmeden yazıldı (lab/PREREGISTRATION.md Ek A + Ek C, H6: Ek F, MOM: Ek U, GRW: Ek W). Terfi otomatik değildir.
 */
import { useEffect, useMemo, useState } from "react";
import { getShadow, type ShadowChampion, type ShadowData, type ShadowHealth, type ShadowReading, type ShadowReadingReport, type ShadowStrategyReport, type ShadowTrade } from "@/lib/api";
import { AlertTriangle, CheckCircle2, Clock, Ghost, Info, RefreshCw } from "lucide-react";

const pct = (v: number | null | undefined, d = 2) =>
    v === null || v === undefined ? "—" : `${v > 0 ? "+" : ""}${v.toFixed(d)}%`;
const tone = (v: number | null | undefined) =>
    v === null || v === undefined ? "var(--text-muted)" : v > 0 ? "var(--success)" : v < 0 ? "var(--danger)" : "var(--text-muted)";

/** Her kuralın düz anlatımı: ne arar, ne zaman alır, ne zaman satar. Kaynak: swing_trader/shadow/rules.py (PARAMS_*).
 *  Kural değişirse (yeni ön kayıt) burası ve "Nasıl çalışır?" sayfası birlikte güncellenir. */
type Rule = {
    short: string; family: string; finds: string; buys: string; sells: string; past: string;
    hold?: number;        // süreli çıkış: en çok bu kadar seans tutulur
    maxHold?: number;     // kazananı tutan kural: kârdaysa en çok bu kadar seans
    money?: boolean;      // bu kuralın paralı sanal hesabı da var (Midas Emirleri)
};
const SAME_EXIT = "Stop: sinyal gününün en düşüğü (alışın en çok %8 altı). Stop olmazsa kapanış 50 günlük ortalamanın altına inince ertesi açılışta. Süre sınırı yok.";
const RULES: Record<string, Rule> = {
    GRW: {
        short: "Ana kural", family: "Büyüyen şirket", money: true,
        finds: "Büyük şirket (en az 1 milyar $), son çeyrek satışı en az %25 büyümüş. Bir süre sıkıştıktan sonra normalin 1.5 katı hacimle 20 günlük zirvesini kırdı.",
        buys: "Sinyalin ertesi açılışında; yalnız piyasa yükselişteyken.",
        sells: SAME_EXIT, past: "+%36 / +%64 (endeks +%102 / +%99)",
    },
    GRWA: {
        short: "Piyasa şartsız ana kural", family: "Büyüyen şirket",
        finds: "Ana kuralla aynı hisseler.",
        buys: "Ertesi açılışta; piyasa düşüşte olsa da alır (tek fark bu).",
        sells: SAME_EXIT, past: "+%76 / +%88 ama düşüş daha derin (−%29)",
    },
    THR: {
        short: "Sıçrama", family: "Büyüyen şirket", money: true,
        finds: "Satışı büyüyen şirket (en az 300 milyon $) tek günde en az %10 yükseldi, hacim normalin en az 3 katı, 20 günlük zirvenin üstünde kapandı. Öncesinde sıkışma aranmaz.",
        buys: "Ertesi açılışta; yalnız piyasa yükselişteyken.",
        sells: SAME_EXIT, past: "+%12 / +%66",
    },
    SML: {
        short: "Küçük şirket kırılımı", family: "Büyüyen şirket",
        finds: "Ana kuralın aynısı, yalnız şirket küçük (300 milyon – 1 milyar $).",
        buys: "Ertesi açılışta; yalnız piyasa yükselişteyken.",
        sells: SAME_EXIT, past: "−%6 / −%8",
    },
    H6: {
        short: "Sade kırılım", family: "Sade kırılım (küçük ve orta şirket)", hold: 8,
        finds: "Küçük ya da orta şirket sıkıştıktan sonra hacimle zirvesini kırdı. Büyüme ve piyasa şartı yok.",
        buys: "Ertesi açılışta, her piyasada.",
        sells: "8. seansın kapanışında. Stop yok.", past: "ayrı ölçülmedi",
    },
    H6S: {
        short: "Frenli kırılım", family: "Sade kırılım (küçük ve orta şirket)", hold: 8,
        finds: "Sade kırılımla aynı hisseler.",
        buys: "Ertesi açılışta; küçük şirket endeksi düşüşteyse almaz, temkinliyse en çok 1 pozisyon.",
        sells: "Stop: alışın 2.5 günlük hareket altı. Stop olmazsa 8. seansın kapanışında.", past: "−%56 / −%30",
    },
    H6SR: {
        short: "Kazananı tut", family: "Sade kırılım (küçük ve orta şirket)", hold: 8, maxHold: 40,
        finds: "Frenli kırılımla aynı hisseler, aynı alış.",
        buys: "Frenli kırılımla aynı.",
        sells: "Stop aynı. 8. seans kapanışında zarardaysa satılır; kârdaysa satılmaz, en yüksek kapanışın 2.5 günlük hareket altından izlenir (en çok 40 seans).",
        past: "−%27 / −%23",
    },
    H5: {
        short: "Bilanço sürprizi", family: "Haber", hold: 20,
        finds: "Şirket kârını beklentinin en az %10 üstünde açıkladı ve açıklamadan sonraki ilk gün yükselişle kapandı.",
        buys: "O günün ertesi açılışında.",
        sells: "Stop: alışın 2.5 günlük hareket altı. Stop olmazsa 20. seansın kapanışında.", past: "−%18 / −%27",
    },
    H4: {
        short: "İçeriden alım", family: "Haber", hold: 20,
        finds: "Son 30 günde en az 2 yönetici kendi parasıyla toplam en az 100.000 $ hisse aldı (resmî bildirim).",
        buys: "Bildirimin ertesi açılışında.",
        sells: "Stop: alışın 2.5 günlük hareket altı. Stop olmazsa 20. seansın kapanışında.", past: "+%16 / −%12",
    },
    MOM: {
        short: "Lider rotasyonu", family: "Lider rotasyonu (ayda bir)",
        finds: "Dev şirketlerden (en az 10 milyar $) son 12 ayda en çok yükselen 10 hisseden biri (son ay sayılmaz) ve 200 günlük ortalamasının üstünde.",
        buys: "Karar ayın son seansında, alım ertesi açılışta; yalnız piyasa yükselişteyken.",
        sells: "Ay sonunda sırası 20'nin altına düşerse ya da 200 günlük ortalamanın altına inerse ertesi açılışta. Stop yok.",
        past: "+%301 / +%22, düşüş −%71",
    },
};
const ORDER = ["GRW", "GRWA", "THR", "SML", "H6", "H6S", "H6SR", "H5", "H4", "MOM"];
const ruleName = (code: string) => RULES[code]?.short ?? code;

const GATE_LABEL: Record<string, string> = {
    "TOPLANIYOR": "Kayıt toplanıyor",
    "BELİRSİZ": "Belirsiz",
    "TERFİ ADAYI": "Canlıya aday",
    "KALDI": "Kaldı",
};

const GATE_COLOR: Record<string, string> = {
    "TOPLANIYOR": "var(--text-muted)",
    "BELİRSİZ": "var(--warning, #f59e0b)",
    "TERFİ ADAYI": "var(--success)",
    "KALDI": "var(--danger)",
};

const STATUS_LABEL: Record<string, string> = {
    PENDING: "⏳ Alış bekliyor",
    OPEN: "🟢 Elde",
    CLOSED: "✅ Satıldı",
    SKIPPED: "⏭️ Alınmadı",
};

const REASON_LABEL: Record<string, string> = {
    NOT_IN_POOL: "Şirket bu kuralın aradığı boyutta ya da işlem hacminde değil",
    NOT_IN_UNIVERSE: "NASDAQ/NYSE hisse senedi değil",
    TICKER_BUSY: "Bu kural aynı hisseyi zaten elde tutuyor",
    NO_ENTRY_BAR: "Alış günü fiyat verisi yok",
    ATR_UNAVAILABLE: "Günlük hareket hesaplanamadı (stop konamaz)",
    NO_PRICE_DATA: "Fiyat verisi yok",
    NO_SIGNAL_BAR: "Sinyal günü fiyat verisi yok",
    STOP: "Stop oldu",
    TIME: "Süre doldu",
    TRAIL: "Satış şartı geldi (iz süren stop ya da kapanış 50 günlük ortalamanın altına indi)",
    NOT_BULL: "Piyasa yükselişte değil",
    NO_GROWTH_DATA: "Büyüme verisi yok ya da eski (SEC)",
    GROWTH_FAIL: "Büyüme şartı tutmuyor (satış %25 büyümemiş ya da net sonuç iyileşmemiş)",
    GAP_BELOW_STOP: "Açılış sinyal gününün dibinin altında geldi",
    TIME_MAX: "En uzun tutuş doldu (40 seans)",
    RANK: "Rotasyon: sırası 20'nin altına düştü",
    TREND: "Rotasyon: 200 günlük ortalamanın altına indi",
    POOL: "Rotasyon: büyük hisse havuzundan çıktı",
    NA: "Rotasyon: skor hesaplanamadı",
    BEAR_REGIME: "Küçük şirket endeksi düşüşte",
    CAUTION_CAPACITY: "Temkinli piyasa: 1 pozisyon sınırı dolu",
};

function Check({ ok, label }: { ok: boolean; label: string }) {
    return (
        <div style={{ display: "flex", gap: 6, fontSize: 12, color: ok ? "var(--success)" : "var(--text-muted)" }}>
            <span>{ok ? "✔" : "○"}</span>
            <span>{label}</span>
        </div>
    );
}

const tsi = (iso: string) =>
    new Date(iso).toLocaleString("tr-TR", {
        weekday: "short", day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit", timeZone: "Europe/Istanbul",
    }) + " TSİ";

/** Koşu sağlığı: kaçırılan seans (kırmızı), eksik koşu (sarı), bekleniyor (gri), tamam (yeşil). */
function HealthBanner({ h }: { h: ShadowHealth }) {
    const overdue = (h.overdue_sessions ?? 0) > 0;
    const fresh = h.last_asof === h.expected_asof;
    const [color, Icon, text]: [string, typeof AlertTriangle, string] = overdue
        ? ["var(--danger)", AlertTriangle,
           `Gölge koşusu ${h.overdue_sessions} seansın kararını kaçırdı (son koşu: ${h.last_asof}). O günlerin sinyalleri ileri teste girmedi — GitHub tetikleyicilerini kontrol edin.`]
        : h.complete
            ? ["var(--success)", CheckCircle2,
               `${h.expected_asof} sinyalleri için koşu tamam${h.on_time ? " · zamanında (açılıştan önce)" : " · GEÇ (açılıştan sonra, değerlendirmeye girmez)"}.`]
            : fresh
                ? ["var(--warning, #f59e0b)", AlertTriangle,
                   `Son koşu eksik: ${h.issues.join(" · ")}. Yedek tetikleyiciler son ana (${tsi(h.next_deadline)}) kadar yeniden deneyecek.`]
                : ["var(--text-muted)", Clock,
                   `${h.expected_asof} sinyalleri için koşu bekleniyor · karar için son an ${tsi(h.next_deadline)}.`];
    return (
        <div className="card" style={{ display: "flex", gap: 10, alignItems: "flex-start", borderLeft: `3px solid ${color}`, padding: "10px 14px" }}>
            <Icon size={17} style={{ color, flexShrink: 0, marginTop: 1 }} />
            <div style={{ fontSize: 13, color: overdue ? color : undefined }}>{text}</div>
        </div>
    );
}

function ChampionCard({ c, h6 }: { c: ShadowChampion; h6?: ShadowStrategyReport }) {
    return (
        <div className="card" style={{ borderLeft: "3px solid var(--accent)" }}>
            <strong>Canlı ürün vs H6 — aynı dönem, aynı maliyet ({c.cost_pct.toFixed(2)}% / işlem)</strong>
            <div style={{ color: "var(--text-muted)", fontSize: 12, margin: "6px 0 12px" }}>
                {c.label}, girişi {c.since} ve sonrası. Hangisi gerçek parayı daha iyi büyütüyor, burada görünür.
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))", gap: 10 }}>
                <div><div style={{ fontSize: 11, color: "var(--text-muted)" }}>Canlı ürün net ort.</div>
                    <div style={{ fontWeight: 700, color: tone(c.net_mean) }}>{pct(c.net_mean)} <span style={{ fontWeight: 400, color: "var(--text-muted)", fontSize: 12 }}>({c.closed} işlem)</span></div></div>
                <div><div style={{ fontSize: 11, color: "var(--text-muted)" }}>H6 net ort.</div>
                    <div style={{ fontWeight: 700, color: tone(h6?.net_mean) }}>{pct(h6?.net_mean)} <span style={{ fontWeight: 400, color: "var(--text-muted)", fontSize: 12 }}>({h6?.eligible_closed ?? 0} işlem)</span></div></div>
                <div><div style={{ fontSize: 11, color: "var(--text-muted)" }}>Canlı ürün kazanma (net)</div>
                    <div style={{ fontWeight: 600 }}>{c.win_rate === undefined ? "—" : `%${c.win_rate.toFixed(0)}`}</div></div>
                <div><div style={{ fontSize: 11, color: "var(--text-muted)" }}>H6 kazanma (net)</div>
                    <div style={{ fontWeight: 600 }}>{h6?.win_rate === undefined ? "—" : `%${h6.win_rate.toFixed(0)}`}</div></div>
            </div>
            {c.dilution_split && (
                <div style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 10 }}>
                    Hisse ihracı kontrolü (ileri ölçüm): girişten önceki 30 günde başvurusu olan işlemler{" "}
                    <strong style={{ color: tone(c.dilution_split.dilution.net_mean) }}>{pct(c.dilution_split.dilution.net_mean)}</strong>{" "}
                    ({c.dilution_split.dilution.closed}) · olmayanlar{" "}
                    <strong style={{ color: tone(c.dilution_split.clean.net_mean) }}>{pct(c.dilution_split.clean.net_mean)}</strong>{" "}
                    ({c.dilution_split.clean.closed}). Fark sürerse filtre kapı olur.
                </div>
            )}
        </div>
    );
}

/** Ek Y: GRW sinyallerine okuma notu — okumanın AL dedikleri, ATLA dediklerinden daha çok kazandırıyor mu? */
function ReadingCard({ r }: { r: ShadowReadingReport }) {
    const color = r.status === "GEÇTİ" ? "var(--success)" : r.status === "KALDI" ? "var(--danger)" : "var(--text-muted)";
    const g = (v: "AL" | "ATLA") => r.groups[v];
    return (
        <div className="card" style={{ borderLeft: `3px solid ${color}`, fontSize: 13 }}>
            <strong>Okuma notu (GRW) · <span style={{ color }}>{r.status}</span></strong>
            <div style={{ color: "var(--text-muted)", margin: "4px 0 8px" }}>
                Her GRW sinyalinde yapay zekâ, açılıştan önce şirketi okur (ne satıyor, büyüme gerçek mi, haberler) ve
                AL ya da ATLA der. GRW yine her sinyali alır; not yalnız kaydedilir. Zamanında okunmuş {r.need_closed} kapanmış
                işlem (her grupta en az {r.need_group}) birikince karşılaştırılır: AL dediklerinin ortalaması ATLA dediklerinden
                yüksek ve ATLA dedikleri zararda ise not canlıya eklenmeye aday olur (Lab v3 Ek Y; en geç {r.deadline}).
            </div>
            {(["AL", "ATLA"] as const).map(v => (
                <div key={v}>
                    <strong style={{ color: v === "AL" ? "var(--success)" : "var(--danger)" }}>{v}</strong>:{" "}
                    {g(v).n} işlem · {g(v).closed} kapandı · ortalama net {g(v).mean_net != null ? `%${g(v).mean_net}` : "—"}
                </div>
            ))}
            <div style={{ color: "var(--text-muted)", marginTop: 4 }}>
                Kapanan {r.closed} / {r.need_closed}
                {r.late ? ` · geç okunan ${r.late} (değerlendirmeye girmez)` : ""}
                {r.missing ? ` · okunamayan ${r.missing}` : ""}
            </div>
        </div>
    );
}

function ReadingNote({ x }: { x: ShadowReading }) {
    if (x.status !== "OK")
        return <div style={{ color: "var(--warning, #f59e0b)" }}>Okuma yazılamadı ({x.status}{x.error ? `: ${x.error}` : ""})</div>;
    const al = x.verdict === "AL";
    return (
        <div style={{ marginTop: 2 }}>
            <strong style={{ color: al ? "var(--success)" : "var(--danger)" }}>Okuma: {x.verdict}</strong>
            {x.late ? " (geç)" : ""}
            {[...(x.reasons || []), ...(x.red_flags || []).map(f => `⚠ ${f}`)].map((s, i) => <div key={i}>· {s}</div>)}
        </div>
    );
}

function Line({ k, children }: { k: string; children: React.ReactNode }) {
    return <div style={{ fontSize: 12, lineHeight: 1.5 }}><span style={{ color: "var(--text-muted)" }}>{k}: </span>{children}</div>;
}

function StrategyCard({ r }: { r: ShadowStrategyReport }) {
    const rule = RULES[r.strategy];
    const g = r.gate;
    const color = GATE_COLOR[g.status] || "var(--text-muted)";
    const ci = r.net_ci95 || [null, null];
    const bench = r.benchmark || "IWM";
    return (
        <div className="card" style={{ borderLeft: `3px solid ${color}` }}>
            <div style={{ display: "flex", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
                <strong>{ruleName(r.strategy)} <span style={{ color: "var(--text-muted)", fontWeight: 400 }}>· {r.strategy}</span></strong>
                <span style={{ color, fontWeight: 700, fontSize: 13 }}>{GATE_LABEL[g.status] || g.status}</span>
            </div>
            {rule && (
                <div style={{ margin: "8px 0 12px" }}>
                    <Line k="Ne arar">{rule.finds}</Line>
                    <Line k="Ne zaman alır">{rule.buys}</Line>
                    <Line k="Ne zaman satar">{rule.sells}</Line>
                    <Line k="Geçmiş sınav (2016–2020 / 2021–26)">{rule.past}</Line>
                    {rule.money && <Line k="Not">Bu kuralın paralı sanal hesabı da var; emirleri Midas Emirleri sayfasında.</Line>}
                </div>
            )}
            <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>
                Canlı kayıt: {r.closed} satılan işlem · {r.months_live.toFixed(1)} ay
                {r.late_decisions > 0 && ` · ${r.late_decisions} geç karar (sayılmaz)`}
                {r.warmup > 0 && ` · ${r.warmup} ısınma kaydı (sayılmaz)`}
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(120px, 1fr))", gap: 10, marginBottom: 12 }}>
                <div><div style={{ fontSize: 11, color: "var(--text-muted)" }}>İşlem başı ortalama (masraf sonrası)</div>
                    <div style={{ fontWeight: 700, color: tone(r.net_mean) }}>{pct(r.net_mean)}</div></div>
                <div><div style={{ fontSize: 11, color: "var(--text-muted)" }}>Ortalamanın olası aralığı</div>
                    <div style={{ fontWeight: 600 }}>{ci[0] === null ? "—" : `${pct(ci[0])} … ${pct(ci[1])}`}</div></div>
                <div><div style={{ fontSize: 11, color: "var(--text-muted)" }}>Kazanan işlem oranı</div>
                    <div style={{ fontWeight: 600 }}>{r.win_rate === undefined ? "—" : `%${r.win_rate.toFixed(0)}`}</div></div>
                <div><div style={{ fontSize: 11, color: "var(--text-muted)" }}>İşlem başı endeks ({bench}) farkı</div>
                    <div style={{ fontWeight: 600, color: tone(r.excess_iwm_mean) }}>{pct(r.excess_iwm_mean)}</div></div>
                <div><div style={{ fontSize: 11, color: "var(--text-muted)" }}>{r.sizing ? "10.000 $ ile olsaydı (%1 risk)" : "10.000 $ ile olsaydı (%10/işlem)"}</div>
                    <div style={{ fontWeight: 600, color: tone(r.portfolio_10pct?.total_pct) }}>{pct(r.portfolio_10pct?.total_pct, 1)}</div></div>
                <div><div style={{ fontSize: 11, color: "var(--text-muted)" }}>Aynı sürede endeks ({bench})</div>
                    <div style={{ fontWeight: 600, color: tone(r.iwm_buy_hold_pct) }}>{pct(r.iwm_buy_hold_pct, 1)}</div></div>
            </div>
            {r.portfolio_no_brake && (
                <div style={{ fontSize: 12, color: "var(--text-muted)", marginBottom: 8 }}>
                    Aynı işlemler, kayıp freni olmadan (her işlemde %1 risk):{" "}
                    <strong style={{ color: tone(r.portfolio_no_brake.total_pct) }}>{pct(r.portfolio_no_brake.total_pct, 1)}</strong>{" "}
                    · en büyük düşüş {pct(r.portfolio_no_brake.max_dd_pct, 1)} (frenli: {pct(r.portfolio_10pct?.total_pct, 1)} · {pct(r.portfolio_10pct?.max_dd_pct, 1)}).
                </div>
            )}
            <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>Canlıya aday olması için dört şart:</div>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(200px, 1fr))", gap: 4 }}>
                <Check ok={g.F1_sample} label={`Yeterli kayıt: ${r.months_live.toFixed(1)} / ${g.need_months} ay ve ${r.eligible_closed} / ${g.need_closed} işlem`} />
                <Check ok={g.F2_net_ci_gt0} label="Ortalama kazanç şansla açıklanamayacak kadar sıfırın üstünde" />
                <Check ok={g.F3_beats_iwm} label={`Hesap endeksi (${bench}) geçiyor`} />
                <Check ok={g.F4_maxdd_lt35} label="En büyük düşüş %35'ten az" />
            </div>
        </div>
    );
}

/** "2026-12-04" → "4 Ara Cum". */
const dayTr = (iso?: string | null) => iso
    ? new Date(iso.slice(0, 10) + "T12:00:00").toLocaleDateString("tr-TR", { day: "numeric", month: "short", weekday: "short" })
    : "—";
const usd = (v?: number | null) => v == null ? "—" : `$${v.toFixed(2)}`;
/** Sinyalden sonraki ilk hafta içi gün (resmî tatil bilinmez; tatilse alış bir sonraki seansa kayar). */
function nextWeekday(iso: string): string {
    const d = new Date(iso.slice(0, 10) + "T12:00:00");
    do { d.setDate(d.getDate() + 1); } while (d.getDay() === 0 || d.getDay() === 6);
    return d.toLocaleDateString("tr-TR", { day: "numeric", month: "short", weekday: "short" });
}

/** Kuralın bu hisseyi neden bulduğunu gösteren ölçü (defterdeki ``key``). */
function evidence(t: ShadowTrade): string | null {
    if (t.key == null) return null;
    if (t.strategy === "H5") return `kâr beklentinin %${t.key.toFixed(0)} üstünde`;
    if (t.strategy === "H4") return `yöneticiler $${Math.round(t.key / 1000)}K hisse aldı`;
    if (t.strategy === "MOM") return `12 ay getirisi %${(t.key * 100).toFixed(0)} (son ay hariç)`;
    if (["GRW", "GRWA", "SML", "THR"].includes(t.strategy)) return `son 12 ay getirisi %${(t.key * 100).toFixed(0)}`;
    return null;
}

/** Son koşuda bir kuralın özeti: kaç hisse buldu, kaçını neden almadı (``last_run[kural]``). */
function runSummary(code: string, v: Record<string, unknown> | null | undefined): { text: string; bad: boolean } {
    if (!v) return { text: "bu koşuda çalışmadı", bad: true };
    if ("error" in v) return { text: `hata: ${String(v.error)}`, bad: true };
    const deferred = "deferred" in v ? ` · ertelendi (${String(v.deferred)}), sonraki koşuda yeniden denenir` : "";
    if (code === "MOM")
        return {
            text: (v.rebalance
                ? `ay sonu kararı verildi: ${String(v.buys ?? 0)} alım, ${String(v.sells ?? 0)} satış`
                : `karar günü değil (ayda bir karar verir${v.last_rebalance ? `; son karar ${dayTr(String(v.last_rebalance))}` : ""})`) + deferred,
            bad: !!deferred,
        };
    let found = Number(v.hits ?? v.events ?? 0);
    let extra = "";
    if (code === "H4") {
        const done = (Array.isArray(v.processed) ? v.processed : []) as { day?: string; events?: number }[];
        found = done.reduce((n, d) => n + Number(d.events ?? 0), 0);
        const waiting = (Array.isArray(v.pending_days) ? v.pending_days.length : 0) - done.length;
        extra = done.length ? ` (${done.map(d => dayTr(d.day)).join(", ")} bildirimleri)` : "";
        if (waiting > 0) extra += ` · ${waiting} gün sırada`;
    }
    const parts = [`${found} hisse buldu${extra}`];
    if (typeof v.PENDING === "number" && v.PENDING > 0) parts.push(`${v.PENDING} alış kararı`);
    for (const k of Object.keys(REASON_LABEL))
        if (typeof v[k] === "number" && (v[k] as number) > 0) parts.push(`${v[k]} alınmadı: ${REASON_LABEL[k]}`);
    const fallback = v.universe_source === "static_fallback";
    if (fallback) parts.push("tarama listesi yedek kaynaktan geldi");
    return { text: parts.join(" · ") + deferred, bad: fallback || !!deferred };
}

/** "Ne zaman satılır" hücresi: satıldıysa ne zaman ve neden; elde ise kuralın satış şartı ve kalan süre. */
function exitCell(t: ShadowTrade): React.ReactNode {
    const rule = RULES[t.strategy];
    if (t.status === "SKIPPED") return "—";
    if (t.status === "CLOSED")
        return <>{dayTr(t.exit_date)} · {usd(t.exit_price)}<div style={{ color: "var(--text-muted)", fontSize: 12 }}>
            {(t.exit_reason && (REASON_LABEL[t.exit_reason] || t.exit_reason)) || ""}{t.bars != null ? ` · ${t.bars} seans tutuldu` : ""}</div></>;
    if (!rule) return "—";
    let left: string | null = null;
    if (t.status === "OPEN" && t.bars != null && rule.hold) {
        if (t.bars < rule.hold) left = `${t.bars}. seans · en geç ${rule.hold - t.bars} seans sonra satılır`;
        else if (rule.maxHold) left = `${t.bars}. seans · kârda olduğu için tutuluyor (en çok ${rule.maxHold} seans)`;
    } else if (t.status === "OPEN" && t.bars != null) {
        left = `${t.bars}. seans · süre sınırı yok`;
    }
    return <>{left && <div style={{ fontWeight: 600 }}>{left}</div>}
        <div style={{ color: "var(--text-muted)", fontSize: 12 }}>{rule.sells}</div></>;
}

export default function ShadowPage() {
    const [data, setData] = useState<ShadowData | null>(null);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState("");
    const [strategy, setStrategy] = useState<string>("all");
    const [hideSkipped, setHideSkipped] = useState(true);

    const load = async () => {
        setLoading(true);
        setError("");
        try {
            setData(await getShadow());
        } catch (e: unknown) {
            const ax = e as { response?: { data?: { detail?: string } }; message?: string };
            setError(ax?.response?.data?.detail || ax?.message || "Gölge verisi alınamadı");
        } finally {
            setLoading(false);
        }
    };
    useEffect(() => { void load(); }, []);

    const rows = useMemo(() => {
        let list: ShadowTrade[] = data?.trades || [];
        if (strategy !== "all") list = list.filter(t => t.strategy === strategy);
        if (hideSkipped) list = list.filter(t => t.status !== "SKIPPED");
        return list;
    }, [data, strategy, hideSkipped]);
    const counts = useMemo(() => {
        const c: Record<string, number> = {};
        for (const t of data?.trades || []) c[t.strategy] = (c[t.strategy] ?? 0) + 1;
        return c;
    }, [data]);
    const skippedHidden = useMemo(() => (data?.trades || [])
        .filter(t => (strategy === "all" || t.strategy === strategy) && t.status === "SKIPPED").length, [data, strategy]);

    if (loading) return <div className="card">Gölge sinyaller yükleniyor…</div>;
    if (error) return <div className="card" style={{ color: "var(--danger)" }}>{error}</div>;
    if (!data) return null;

    const strategies = data.report
        ? Object.values(data.report.strategies).sort((a, b) => ORDER.indexOf(a.strategy) - ORDER.indexOf(b.strategy))
        : [];

    return (
        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 12 }}>
                <div>
                    <h1 style={{ display: "flex", alignItems: "center", gap: 8, margin: 0 }}>
                        <Ghost size={22} /> Gölge Sinyaller
                    </h1>
                    <p style={{ color: "var(--text-muted)", margin: "6px 0 0", fontSize: 13, maxWidth: 820 }}>
                        Burada 10 kural <strong>gerçek para olmadan</strong> izlenir: her gece her kural kendi şartına uyan hisseyi
                        bulur ve &quot;alsaydı ne olurdu&quot; diye kendi defterine yazar. Kurallar birbirinin kaydına dokunmaz ve
                        sonradan değiştirilmez. Geçmiş sınavda hiçbiri iki dönemde de endeksi geçemedi; geçerli kanıt yalnız
                        buradaki canlı kayıttan gelebilir. Paralı sanal hesaplar (ana kural, sıçrama, eski kurallar) ayrıdır:
                        Midas Emirleri ve Sanal İşlemler sayfalarında.
                    </p>
                </div>
                <button className="btn-secondary" onClick={() => void load()}>
                    <RefreshCw size={15} style={{ marginRight: 6 }} /> Yenile
                </button>
            </div>

            <div className="card" style={{ display: "flex", gap: 10, alignItems: "flex-start" }}>
                <Info size={18} style={{ color: "var(--accent)", flexShrink: 0, marginTop: 2 }} />
                <div style={{ fontSize: 13 }}>
                    {data.report
                        ? <>Kayıt <strong>{dayTr(data.report.live_start)}</strong> gününden beri tutuluyor · son işlenen seans <strong>{dayTr(data.report.asof)}</strong>
                            {data.h4_observation_start && <> · içeriden alım kuralının ilk 30 günü ısınma sayılır ({dayTr(data.h4_observation_start)} başlangıç)</>}
                            <div style={{ fontSize: 12, marginTop: 8, fontWeight: 600 }}>Son koşuda her kural ne buldu?</div>
                            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))", gap: "2px 16px", marginTop: 2 }}>
                                {ORDER.map(code => {
                                    const r = runSummary(code, data.last_run?.[code] as Record<string, unknown> | null | undefined);
                                    return (
                                        <div key={code} style={{ fontSize: 12, color: r.bad ? "var(--danger)" : "var(--text-muted)" }}>
                                            <span style={{ color: r.bad ? "var(--danger)" : "var(--text-primary)" }}>{ruleName(code)}:</span> {r.text}
                                        </div>
                                    );
                                })}
                            </div>
                            <div style={{ color: "var(--text-muted)", fontSize: 12, marginTop: 4 }}>
                                Bir kural dört şartı da geçerse &quot;Canlıya aday&quot; olur; bu yalnız gerçek para tartışmasını açar, kendiliğinden canlıya alınmaz.
                                Alış saatinden sonra yazılan (geç) kararlar ve ısınma dönemi kayıtları değerlendirmeye girmez.
                            </div></>
                        : "Gölge koşusu henüz çalışmadı. İlk koşudan sonra burada veri görünecek."}
                </div>
            </div>

            {data.health && <HealthBanner h={data.health} />}

            {strategies.length > 0 && (
                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(340px, 1fr))", gap: 16 }}>
                    {strategies.map(r => <StrategyCard key={r.strategy} r={r} />)}
                </div>
            )}

            {data.report?.reading && <ReadingCard r={data.report.reading} />}

            {data.report?.champion && <ChampionCard c={data.report.champion} h6={data.report.strategies["H6"]} />}

            <div className="card">
                <strong>İşlemler: hangi kural, hangi hisseyi, ne zaman buldu; ne zaman alır, ne zaman satar</strong>
                <div style={{ color: "var(--text-muted)", fontSize: 12, margin: "4px 0 10px", lineHeight: 1.55 }}>
                    Her satır bir kuralın bir hisse için verdiği karardır. <b>Bulundu</b>: sinyalin oluştuğu ABD kapanış günü.{" "}
                    <b>Alış</b>: kural sinyalin ertesi açılışında alır. <b>Ne zaman satılır</b>: elde ise kuralın satış şartı ve kaçıncı seansta olduğu;
                    satıldıysa tarihi ve nedeni. <b>Sonuç</b>: masraf sonrası kâr/zarar (elde ise son kapanışa göre).
                    &quot;Günlük hareket&quot; = hissenin son 14 gündeki ortalama günlük oynaması. Aynı hisse birden çok kuralın defterinde olabilir.
                </div>
                <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap", marginBottom: 12 }}>
                    {(["all", ...ORDER] as const).map(code => (
                        <button key={code} className={strategy === code ? "btn-primary" : "btn-secondary"}
                            style={{ padding: "4px 10px", fontSize: 12 }} title={code === "all" ? undefined : RULES[code]?.finds}
                            onClick={() => setStrategy(code)}>
                            {code === "all" ? "Tümü" : `${ruleName(code)} (${counts[code] ?? 0})`}
                        </button>
                    ))}
                </div>
                <div style={{ display: "flex", gap: 12, alignItems: "center", flexWrap: "wrap", marginBottom: 10 }}>
                    <label style={{ display: "flex", gap: 6, alignItems: "center", fontSize: 12, cursor: "pointer" }}>
                        <input type="checkbox" checked={hideSkipped} onChange={e => setHideSkipped(e.target.checked)} />
                        Alınmayanları gizle
                    </label>
                    <span style={{ color: "var(--text-muted)", fontSize: 12 }}>
                        {rows.length} satır gösteriliyor{hideSkipped && skippedHidden > 0 ? ` · ${skippedHidden} alınmayan karar gizli (kural buldu ama şartı tutmadığı için almadı)` : ""}
                        {data.total_trades > data.trades.length ? ` · en yeni ${data.trades.length} / ${data.total_trades} kayıt` : ""}
                    </span>
                </div>
                <div style={{ overflowX: "auto" }}>
                    <table className="data-table" style={{ width: "100%", fontSize: 13 }}>
                        <thead>
                            <tr>
                                <th>Kural</th><th>Hisse</th><th>Neden bulundu</th><th>Bulundu</th><th>Alış</th>
                                <th>Stop</th><th>Ne zaman satılır</th><th>Durum</th><th>Sonuç</th>
                            </tr>
                        </thead>
                        <tbody>
                            {rows.map(t => {
                                const ev = evidence(t);
                                const flags = [t.late_decision ? "geç karar (sayılmaz)" : null, t.warmup ? "ısınma (sayılmaz)" : null].filter(Boolean).join(" · ");
                                return (
                                <tr key={t.id} style={{ verticalAlign: "top" }}>
                                    <td style={{ whiteSpace: "nowrap" }}>
                                        <div style={{ fontWeight: 600 }}>{ruleName(t.strategy)}</div>
                                        <div style={{ color: "var(--text-muted)", fontSize: 11 }}>{t.strategy}</div>
                                    </td>
                                    <td style={{ fontWeight: 700 }}>{t.ticker}</td>
                                    <td style={{ minWidth: 220, maxWidth: 320, fontSize: 12 }}>
                                        {RULES[t.strategy]?.finds ?? "—"}
                                        {ev && <div style={{ color: "var(--accent)" }}>{ev}</div>}
                                        {t.reading && <ReadingNote x={t.reading} />}
                                    </td>
                                    <td style={{ whiteSpace: "nowrap" }}>{dayTr(t.signal_date)}</td>
                                    <td style={{ whiteSpace: "nowrap" }}>
                                        {t.status === "SKIPPED" ? <span style={{ color: "var(--text-muted)" }}>alınmadı</span>
                                            : t.entry_date ? <>{dayTr(t.entry_date)} açılış<div>{usd(t.entry_price)}</div></>
                                            : <span title="Resmî tatilse alış bir sonraki seansa kayar">{nextWeekday(t.signal_date)} açılışında alınır</span>}
                                    </td>
                                    <td>{t.stop ? usd(t.stop) : <span style={{ color: "var(--text-muted)" }}>{t.status === "SKIPPED" ? "—" : t.entry_date ? "stop yok" : "alışta belli olur"}</span>}</td>
                                    <td style={{ minWidth: 220, maxWidth: 340 }}>{exitCell(t)}</td>
                                    <td style={{ minWidth: 130 }}>
                                        {STATUS_LABEL[t.status] || t.status}
                                        {t.reason && <div style={{ color: "var(--text-muted)", fontSize: 12 }}>{REASON_LABEL[t.reason] || t.reason}</div>}
                                        {flags && <div style={{ color: "var(--warning, #f59e0b)", fontSize: 12 }}>{flags}</div>}
                                    </td>
                                    <td style={{ whiteSpace: "nowrap" }}>
                                        {t.net_pct == null && t.ret_pct == null ? "—" : <>
                                            <div style={{ fontWeight: 700, color: tone(t.net_pct ?? t.ret_pct) }}>{pct(t.net_pct ?? t.ret_pct)}</div>
                                            <div style={{ color: "var(--text-muted)", fontSize: 11 }}>
                                                {t.status === "OPEN" && t.mark_date ? `${dayTr(t.mark_date)} kapanışı ${usd(t.mark_price)}` : `masrafsız ${pct(t.ret_pct)}`}
                                            </div>
                                            {t.iwm_ret != null && <div style={{ color: "var(--text-muted)", fontSize: 11 }}>aynı sürede endeks {pct(t.iwm_ret)}</div>}
                                        </>}
                                    </td>
                                </tr>
                                );
                            })}
                            {rows.length === 0 && (
                                <tr><td colSpan={9} style={{ color: "var(--text-muted)", textAlign: "center", padding: 18 }}>
                                    {skippedHidden > 0
                                        ? "Bu seçimde alınan işlem yok; kuralın bulup almadığı kararları görmek için “Alınmayanları gizle” işaretini kaldırın."
                                        : "Bu kural henüz hiçbir hisse bulmadı."}
                                </td></tr>
                            )}
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
    );
}
