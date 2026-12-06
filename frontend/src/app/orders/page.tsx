"use client";
/**
 * MİDAS EMİRLERİ — ana kural GRW (büyüme + kırılım) paper hesabından bugünün uygulanabilir emir listesi.
 * AL: açılışta (adet + koruyucu stop) · SAT: kapanış 50 günlük ortalamanın altına indiyse açılışta · TUT: geçerli stop.
 * Kurallar GRW ile birebir (Lab v3 Ek W); bu sayfa yalnız okur (strateji kodu değişmez).
 * Kapanana kadar eski H6S pozisyonları ayrı bir kartta listelenir (kendi kuralıyla: 8. seans kapanışı).
 */
import { useEffect, useState } from "react";
import Link from "next/link";
import { getOrders, type OrderPos, type OrderWhy, type OrdersData, type OrdersPlan } from "@/lib/api";
import { growthText } from "@/lib/scanText";
import { ClipboardList, RefreshCw } from "lucide-react";

const usd = (v: number) => `$${v.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
const day = (iso: string) => {
    const d = new Date(iso + "T12:00:00");
    return d.toLocaleDateString("tr-TR", { day: "numeric", month: "short", weekday: "short" });
};
const ROW: React.CSSProperties = {
    display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))", gap: 8, padding: "8px 0",
    borderBottom: "1px solid var(--border)",
};

const NOTE: React.CSSProperties = { gridColumn: "1 / -1", fontSize: 12, color: "var(--text-muted)", lineHeight: 1.5 };
const signed = (v: number, d = 1) => `${v >= 0 ? "+" : "−"}%${Math.abs(v).toFixed(d)}`;

/** Neden bulundu: hangi gün, hangi sinyal, büyüme rakamları, son 12 ay. Tarama kaydı yoksa yalnız gün. */
function Why({ w, thrust, price }: { w: OrderWhy; thrust: boolean; price?: number }) {
    if (!w.found_day) return null;
    const g = growthText(w.growth);
    return (
        <div style={NOTE}>
            <b>Neden:</b> {day(w.found_day)} kapanışında {thrust ? "hacimli sıçrama yaptı" : "sakinleşme sonrası hacimli kırılım verdi"}
            {price ? ` (${usd(price)})` : ""}
            {g ? ` · ${g}` : ""}
            {w.ret_12m != null ? ` · son 12 ay ${signed(100 * w.ret_12m, 0)}` : ""}
            {" · "}<Link href={`/scans?asof=${w.found_day}`}>o günün taraması →</Link>
        </div>
    );
}

/** Açık pozisyonun bugünkü hâli: son fiyat ve kâr/zarar, kaç seanstır elde, stopa ve satış çizgisine uzaklık. */
function Standing({ p, sma }: { p: OrderPos; sma: number }) {
    if (p.last_price == null) {
        return <div style={NOTE}>Son fiyat henüz yok: ilk gece denetiminden sonra kâr/zarar burada görünür.</div>;
    }
    const up = (p.pnl_pct ?? 0) >= 0;
    return (
        <div style={NOTE}>
            <b>Şu an:</b> son kapanış {usd(p.last_price)}{p.price_day ? ` (${day(p.price_day)})` : ""} ·{" "}
            <span style={{ color: up ? "var(--success)" : "var(--danger)", fontWeight: 600 }}>
                {signed(p.pnl_pct ?? 0, 2)} ({up ? "+" : "−"}{usd(Math.abs(p.pnl_usd ?? 0))})
            </span>
            {p.sessions != null ? ` · ${p.sessions}. seans` : ""}
            {p.to_stop_pct != null ? ` · stop %${Math.abs(p.to_stop_pct).toFixed(1)} ${p.to_stop_pct >= 0 ? "aşağıda" : "yukarıda (stop çalışmış olmalı)"}` : ""}
            {p.sma_level != null && p.to_sma_pct != null
                ? ` · satış çizgisi (${sma} günlük ortalama) ${usd(p.sma_level)}: fiyat %${Math.abs(p.to_sma_pct).toFixed(1)} ${p.to_sma_pct >= 0 ? "üstünde" : "altında"}`
                : ""}
        </div>
    );
}

function Section({ title, tone, empty, children }: { title: string; tone: string; empty: string; children: React.ReactNode }) {
    const hasRows = Array.isArray(children) ? children.length > 0 : !!children;
    return (
        <div className="card" style={{ borderLeft: `3px solid ${tone}` }}>
            <strong style={{ color: tone }}>{title}</strong>
            <div style={{ marginTop: 10 }}>
                {hasRows ? children : <div style={{ color: "var(--text-muted)", fontSize: 13 }}>{empty}</div>}
            </div>
        </div>
    );
}

/** Bir hesabın (ana kural ya da sıçrama hesabı) AL / SAT / TUT bölümleri — iki hesapta emir kuralları aynı. */
function Plan({ d, emptyBuy }: { d: OrdersPlan; emptyBuy: string }) {
    const maxStop = d.max_stop_pct ?? 8;
    const sma = d.sma ?? 50;
    const thrust = d.strategy === "THR";
    return (
        <>
            <Section title={`🟢 Açılışta AL (${d.buy.length})`} tone="var(--success)"
            empty={emptyBuy}>
            {d.buy.map(b => (
                <div key={b.ticker} style={ROW}>
                    <div><strong style={{ fontSize: "1.05rem" }}>{b.ticker}</strong>{b.overdue && <span style={{ color: "var(--danger)", fontSize: 12 }}> · giriş günü geçti</span>}</div>
                    <div>{b.shares} adet · ~{usd(b.est_cost)}</div>
                    <div style={{ color: "var(--danger)" }} title="Açılış kırılım gününün dibinde ya da altındaysa kural işlem yapmaz">
                        Açılış {usd(b.signal_low ?? 0)} ya da altındaysa ALMA
                    </div>
                    <div title="Alış fiyatı kesinleşince: bu iki seviyeden yüksek olanı">
                        Stop: {usd(b.signal_low ?? 0)} ile alışın %{maxStop} altından yüksek olanı{" "}
                        <span style={{ color: "var(--text-muted)" }}>(~{usd(b.est_stop)})</span>
                    </div>
                    <div style={{ color: "var(--text-muted)" }}>Al {day(b.buy_day)} açılış</div>
                    <Why w={b} thrust={thrust} price={b.est_price} />
                </div>
            ))}
        </Section>

        <Section title={`🔴 Bugün açılışta SAT (${d.sell.length})`} tone="var(--danger)"
            empty="Bugün satılacak pozisyon yok.">
            {d.sell.map(p => (
                <div key={p.ticker} style={ROW}>
                    <div><strong style={{ fontSize: "1.05rem" }}>{p.ticker}</strong></div>
                    <div>{p.shares} adet · alış {usd(p.entry_price)}</div>
                    <div>Açılışta piyasa emriyle sat; stop emrini iptal et</div>
                    <div style={{ color: "var(--text-muted)" }}>Son kapanış {sma} günlük ortalamanın altında</div>
                    <Standing p={p} sma={sma} />
                </div>
            ))}
        </Section>

        <Section title={`⏸ TUT (${d.hold.length})`} tone="var(--accent)" empty="Açık pozisyon yok.">
            {d.hold.map(p => (
                <div key={p.ticker} style={ROW}>
                    <div><strong>{p.ticker}</strong></div>
                    <div>{p.shares} adet · alış {usd(p.entry_price)}</div>
                    <div>Stop: <strong>{usd(p.stop)}</strong> (Midas&apos;ta açık kalsın)</div>
                    <div style={{ color: "var(--text-muted)" }}>Satış: kapanış {sma} günlük ortalamanın altına inince</div>
                    <Standing p={p} sma={sma} />
                    <Why w={p} thrust={thrust} />
                </div>
            ))}
        </Section>
        </>
    );
}

export default function OrdersPage() {
    const [data, setData] = useState<OrdersData | null>(null);
    const [error, setError] = useState("");
    const [loading, setLoading] = useState(true);
    const load = async () => {
        setLoading(true);
        setError("");
        try {
            setData(await getOrders());
        } catch (e: unknown) {
            const ax = e as { response?: { status?: number; data?: { detail?: string } }; message?: string };
            setError(ax?.response?.status === 401 ? "Emirleri görmek için giriş yapın." : (ax?.response?.data?.detail || ax?.message || "Emirler alınamadı"));
        } finally {
            setLoading(false);
        }
    };
    useEffect(() => { void load(); }, []);

    if (loading) return <div className="card">Emirler hazırlanıyor…</div>;
    if (error) return <div className="card" style={{ color: "var(--danger)" }}>{error}</div>;
    if (!data) return null;

    const maxStop = data.max_stop_pct ?? 8;
    const sma = data.sma ?? 50;
    const old = data.legacy_h6s;

    return (
        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 12 }}>
                <div>
                    <h1 style={{ display: "flex", alignItems: "center", gap: 8, margin: 0 }}>
                        <ClipboardList size={22} /> Midas Emirleri · {day(data.session)}
                    </h1>
                    <p style={{ color: "var(--text-muted)", margin: "6px 0 0", fontSize: 13, maxWidth: 860 }}>
                        Ana kuralın (büyüme + kırılım) bugünkü planı. Kurallar sabit: açılışta al, alır almaz koruyucu stop gir
                        (kırılım gününün dibi; alış fiyatının en çok %{maxStop} altı). Kapanış {sma} günlük ortalamanın altına
                        inerse ertesi açılışta sat. Kâr hedefi ve süre sınırı yok.
                        Hesap {usd(data.account)}{data.start != null && data.start !== data.account ? ` (başlangıç ${usd(data.start)} + kapanan işlemlerin net sonucu)` : ""} · bağlı {usd(data.held)} · boş {usd(data.free)}{data.idle_pct != null ? ` (%${data.idle_pct})` : ""}.
                        {data.fee_per_order ? ` Her emir ${usd(data.fee_per_order)} Midas ücreti (net sonuca dahil).` : ""}
                    </p>
                </div>
                <button className="btn-secondary" onClick={() => void load()}>
                    <RefreshCw size={15} style={{ marginRight: 6 }} /> Yenile
                </button>
            </div>

            <div className="card" style={{ borderLeft: "3px solid var(--accent)", fontSize: 13 }}>
                <strong>Bu liste sanal (paper) hesap içindir.</strong> Bu kural yalnız satışı en az %25 büyüyen ve net sonucu (kâr ya da zarar) bir yıl öncesinden iyi olan
                şirketlerdeki kırılımları alır ve yalnız piyasa yükselişteyken alım yapar. Geçmiş testte hesabı büyüttü
                (2016–2020 +%36, 2021–26 +%64) ama endeksin gerisinde kaldı (+%102 ve +%99) ve sonuçlar görüldükten sonra
                seçildi (Lab v3 Ek V, W, X). Gerçek değeri ileri testte ölçülüyor (Gölge sayfası).
            </div>

            {data.loss_streak_brake && (
                <div className="card" style={{ borderLeft: "3px solid #f59e0b", fontSize: 13 }}>
                    ⚠ <strong>Kayıp serisi freni aktif:</strong> son 2 işlem zararla kapandı. Yeni pozisyonlarda işlem başına
                    risk %{data.risk_pct ?? 0.5} (normalin yarısı); ilk kârlı kapanışta normale dönülür.
                </div>
            )}

            <Plan d={data} emptyBuy="Bugün alınacak hisse yok (piyasa yükselişte değil ya da büyüyen şirkette kırılım yok — bu da bir karar)." />

            {data.thr && (
                <>
                    <div className="card" style={{ borderLeft: "3px solid #3b82f6", fontSize: 13 }}>
                        <strong>Sıçrama hesabı (THR) — ayrı sanal hesap</strong>
                        <div style={{ color: "var(--text-muted)", marginTop: 4 }}>
                            Satışı büyüyen bir şirket bir günde en az %10 yükselip normalin en az 3 katı hacimle 20 günün zirvesine
                            çıkarsa (öncesinde sakinleşme aranmaz) ve piyasa yükselişteyse ertesi açılışta alınır. Stop ve satış kuralı
                            ana kuralla aynı. Geçmiş testte tek başına +%12 (2016–2020) ve +%66 (2021–26) yaptı, endeksin altında kaldı;
                            kârı birkaç büyük işlemden geldi (Lab v3 Ek AF, AG).
                            Hesap {usd(data.thr.account)} · bağlı {usd(data.thr.held)} · boş {usd(data.thr.free)}.
                            {data.thr.loss_streak_brake ? " Kayıp serisi freni aktif (risk yarıda)." : ""}
                        </div>
                    </div>
                    <Plan d={data.thr} emptyBuy="Bugün sıçrama hesabında alınacak hisse yok." />
                </>
            )}

            {old && (
                <div className="card" style={{ borderLeft: "3px solid var(--text-muted)", fontSize: 13 }}>
                    <strong>Eski kuraldan (H6S) kalan pozisyonlar</strong>
                    <div style={{ color: "var(--text-muted)", margin: "4px 0 8px" }}>
                        H6S 28 Kasım 2026&apos;da ana kural olmaktan çıkarıldı ve yeni pozisyon açmıyor. Aşağıdakiler kendi
                        kuralıyla kapanır: stop = alış − {old.stop_atr}×ATR, {old.hold_sessions}. seans kapanışında satış.
                    </div>
                    {old.buy.map(b => (
                        <div key={`b-${b.ticker}`} style={ROW}>
                            <div><strong>{b.ticker}</strong> · AL</div>
                            <div>{b.shares} adet · ~{usd(b.est_cost)}</div>
                            <div>Stop: alış − {usd(b.stop_distance)}</div>
                            <div style={{ color: "var(--text-muted)" }}>Al {day(b.buy_day)}{b.sell_day ? ` · Sat ${day(b.sell_day)} kapanış` : ""}</div>
                        </div>
                    ))}
                    {old.sell.map(p => (
                        <div key={`s-${p.ticker}`} style={ROW}>
                            <div><strong>{p.ticker}</strong> · <span style={{ color: "var(--danger)" }}>SAT</span></div>
                            <div>{p.shares} adet · alış {usd(p.entry_price)}</div>
                            <div>{p.overdue ? "Gecikti, hemen piyasa emriyle sat" : "Bugün kapanışa yakın piyasa emriyle sat"}</div>
                            <div style={{ color: "var(--text-muted)" }}>{day(p.entry_day)}{p.sell_day ? ` → ${day(p.sell_day)}` : ""}</div>
                        </div>
                    ))}
                    {old.hold.map(p => (
                        <div key={`h-${p.ticker}`} style={ROW}>
                            <div><strong>{p.ticker}</strong> · TUT</div>
                            <div>{p.shares} adet · alış {usd(p.entry_price)}</div>
                            <div>Stop: <strong>{usd(p.stop)}</strong></div>
                            <div style={{ color: "var(--text-muted)" }}>{p.sell_day ? `Sat ${day(p.sell_day)} kapanış` : ""}</div>
                        </div>
                    ))}
                </div>
            )}
        </div>
    );
}
