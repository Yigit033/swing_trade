import type { Metadata } from "next";
import type { ReactNode } from "react";
import Link from "next/link";
import { BookOpen } from "lucide-react";

export const metadata: Metadata = {
    title: "Nasıl çalışır? | Swing Trade",
    description: "Ürün bugün ne yapıyor: gece taraması, üç sanal hesap, hisse bulma adımları ve hangi sayfa ne işe yarar.",
};

/* Bu sayfa ürünün BUGÜNKÜ halini anlatır. Bir kural ya da sayfa değişince burası da güncellenmeli:
   kurallar → swing_trader/shadow/rules.py (PARAMS_GRW / PARAMS_THR), gece akışı → api/auto_scan.py,
   menü → components/Layout/Sidebar.tsx. */

const NIGHT: [string, string][] = [
    ["Kışın 00:45 · yazın 23:45 (TR)", "ABD kapanışından ~45 dakika sonra tetik gelir. Takılırsa bir saat sonra ve gece boyunca yeniden denenir."],
    ["1. adım", "Bir gün önce verilen alım kararları o günün açılış fiyatıyla açılır."],
    ["2. adım", "Açık pozisyonlar kontrol edilir: stop oldu mu, satış şartı geldi mi."],
    ["3. adım", "Tarama: önce eski kurallar, sonra ana kural, sonra sıçrama hesabı. Sonuç ana sayfadaki “Ana kural ne buldu?” kartına tarama saatiyle yazılır."],
    ["Sabaha kadar", "Gölge kayıtlar güncellenir (işlem açmaz, yalnız izler)."],
    ["Ertesi gün", "Midas Emirleri sayfasında “bugün ne alınır, ne satılır” listesi hazırdır."],
];

const ACCOUNTS: [string, string, string, string][] = [
    [
        "Ana kural (GRW)",
        "Büyük ve likit şirket (piyasa değeri en az 1 milyar $, fiyat en az 10 $). Bir süre sıkıştıktan sonra, ortalamanın en az 1.5 katı hacimle 20 günlük zirvesini kırmış. Son çeyrek satışı bir yıl öncesine göre en az %25 büyümüş, net sonucu da iyileşmiş.",
        "Yalnız piyasa yükselişteyken: SPY son 5 kapanışın en az 4’ünde 50 ve 200 günlük ortalamasının üstünde.",
        "Stop: kırılım gününün en düşüğü (alıştan en çok %8 aşağıda). Stop olmazsa: kapanış 50 günlük ortalamanın altına inince ertesi açılışta.",
    ],
    [
        "Sıçrama hesabı (THR)",
        "Piyasa değeri en az 300 milyon $. Tek günde en az %10 yükselmiş, hacim ortalamanın en az 3 katı, 20 günlük zirvenin üstünde kapanmış. Aynı büyüme şartı.",
        "Ana kuralla aynı (yalnız yükselişte).",
        "Ana kuralla aynı.",
    ],
    [
        "Eski kurallar (kontrol grubu)",
        "Tarayıcı sayfasındaki kalite puanı eşiği geçen küçük ve orta şirket sinyalleri. Ana kuralla kıyas için tutuluyor; Ayarlar’dan kapatılabilir.",
        "Yükselişte alır; temkinli piyasada sınırlı sayıda pozisyon (varsayılan 1); düşüşte almaz.",
        "Stop, iki kâr hedefi, iz süren stop ve süre sınırı.",
    ],
];

const FIND: [string, string][] = [
    ["Ön eleme (Finviz)", "O gün yükselen, 20 günlük yeni zirve yapan ve 50 günlük ortalamasının üstündeki hisseler. Genelde 100–400 hisse."],
    ["Kırılım", "Fiyat geçmişi indirilir: sıkışma var mı, kırılım günü yeşil mi, hacim yeterli mi. Genelde 0–10 hisse kalır."],
    ["Büyüklük", "Yeterince büyük ve likit mi. Küçük kalanlar “küçük şirket kırılımı” olarak yalnız izlenir."],
    ["Büyüme (SEC bilançosu)", "Satış en az %25 büyümüş ve net sonuç iyileşmiş mi. Tutmuyorsa “büyüme şartı yok”."],
    ["Piyasa", "Piyasa yükselişte mi. Değilse “piyasa şartı yok → alınmadı”."],
    ["Sıra ve boyut", "Birden çok aday varsa son 12 ayda en çok yükselen önce. İşlem başına hesabın %1’i riske edilir (art arda 2 zarardan sonra %0.5); tek pozisyon hesabın en çok %25’i."],
];

const PAGES: [string, [string, string, string][]][] = [
    ["Her gün baktıkların", [
        ["/", "Ana Sayfa", "Otomatik işler çalıştı mı, piyasa durumu, gece taramasının bulduğu hisseler, üç hesabın özeti ve eldeki hisseler."],
        ["/orders", "Midas Emirleri", "Bugün Midas’ta ne alınır, ne satılır, stop nereye konur; her hissenin neden bulunduğu ve eldekilerin son fiyatı, kâr/zararı. Ana kural ve sıçrama hesabı ayrı bloklarda."],
        ["/scans", "Tarama Ayrıntısı", "Ana kuralın gece taraması hisse hisse: kaç aday geldi, hangisi hangi şartta kaldı, sinyal verenler neden alındı ya da alınmadı."],
        ["/trades", "Sanal İşlemler", "Üç sanal hesabın bütün işlemleri; üstten hesap seçilir."],
        ["/pending", "Bekleyen Alımlar", "Kararı verilmiş, ertesi açılışı bekleyen alımlar."],
        ["/performance", "Performans", "Hesapların kâr/zararı, sekme sekme: ana kural, sıçrama, eski kurallar."],
    ]],
    ["İzleme ve araçlar", [
        ["/shadow", "Gölge Sinyaller", "İşlem açmadan kâğıt üstünde izlenen 12 kural (10'u güçlenen hisseyi, 2'si düşeni alır). Her kuralın ne aradığı, hangi hisseyi ne zaman bulduğu, ne zaman alıp sattığı burada."],
        ["/lookup", "Hisse Sorgula", "Duyduğunuz bir hisseyi yazın: gölgedeki 12 kural ve eski kurallar o hisse için AL diyor mu, hangi şart tutmuyor. Kayıt yazmaz."],
        ["/charts", "Grafikler", "Tek bir hissenin grafiği."],
        ["/chat", "Yapay Zekâ", "Yapay zekâ ile haftalık performans özeti ve sinyal testi. Karar vermez."],
        ["/settings", "Ayarlar", "Otomatik tarama açık/kapalı ve eski kuralların ayarları. Ana kuralın ve sıçrama hesabının ayarı yoktur; kuralları sabittir."],
    ]],
    ["Eski kurallar (kontrol grubu)", [
        ["/scanner", "Tarayıcı", "Eski kurallarla elle tarama (kalite puanı)."],
        ["/scanner/history", "Tarama Geçmişi", "Eski kuralların geçmiş taramaları."],
        ["/edge", "Sinyal Karnesi", "Eski kuralların sinyalleri sonradan ne yaptı."],
        ["/backtest", "Geçmiş Test", "Eski kuralların geçmiş testi. Ana kuralın testi burada değil; laboratuvar dosyalarında."],
    ]],
];

const cell = { padding: "8px 10px", verticalAlign: "top" as const, borderBottom: "1px solid var(--border)" };

function Section({ title, note, children }: { title: string; note?: string; children: ReactNode }) {
    return (
        <section style={{ marginBottom: 30 }}>
            <h2 style={{ margin: "0 0 6px", fontSize: "1.05rem", fontWeight: 800 }}>{title}</h2>
            {note && <p style={{ margin: "0 0 10px", fontSize: "0.8rem", color: "var(--text-muted)", lineHeight: 1.6 }}>{note}</p>}
            <div className="glass-card" style={{ padding: "8px 12px", overflowX: "auto" }}>{children}</div>
        </section>
    );
}

function Table({ head, rows }: { head: string[]; rows: ReactNode[][] }) {
    return (
        <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.8rem", lineHeight: 1.55, color: "var(--text-secondary)" }}>
            <thead>
                <tr>
                    {head.map((h) => (
                        <th key={h} style={{ ...cell, textAlign: "left", fontSize: "0.7rem", letterSpacing: "0.05em", textTransform: "uppercase", color: "var(--text-muted)" }}>{h}</th>
                    ))}
                </tr>
            </thead>
            <tbody>
                {rows.map((r, i) => (
                    <tr key={i}>
                        {r.map((c, j) => (
                            <td key={j} style={{ ...cell, ...(j === 0 ? { color: "var(--text-primary)", fontWeight: 600, whiteSpace: "nowrap" } : {}) }}>{c}</td>
                        ))}
                    </tr>
                ))}
            </tbody>
        </table>
    );
}

export default function HowItWorksPage() {
    return (
        <div style={{ maxWidth: 980, margin: "0 auto", padding: "24px 18px 48px" }}>
            <header style={{ marginBottom: 26 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 10 }}>
                    <div style={{ width: 44, height: 44, borderRadius: 12, border: "1px solid var(--border)", display: "flex", alignItems: "center", justifyContent: "center" }}>
                        <BookOpen size={22} color="var(--accent)" />
                    </div>
                    <div>
                        <h1 style={{ margin: 0, fontSize: "1.55rem", fontWeight: 800, letterSpacing: "-0.02em" }}>Nasıl çalışır?</h1>
                        <p style={{ margin: "4px 0 0", fontSize: "0.8rem", color: "var(--text-muted)" }}>
                            Ürün bugün ne yapıyor, hisseyi nasıl buluyor, hangi sayfa ne işe yarıyor.
                        </p>
                    </div>
                </div>
                <p style={{ fontSize: "0.85rem", lineHeight: 1.65, color: "var(--text-secondary)", margin: 0 }}>
                    Ürün her gece kendiliğinden tarar, üç sanal hesapta alım satım yapar ve ertesi gün için Midas emir listesini hazırlar.
                    Gerçek emir vermez; Midas’taki işlemi sen yaparsın.
                </p>
            </header>

            <Section title="1. Her gece ne olur?" note="Hiçbir şeye basman gerekmez. Sıra her gece aynıdır.">
                <Table head={["Ne zaman", "Ne olur"]} rows={NIGHT} />
            </Section>

            <Section title="2. Üç sanal hesap" note="Her biri ayrı 10.000 $ ile başlar ve birbirinin parasına dokunmaz.">
                <Table head={["Hesap", "Ne alır", "Ne zaman alır", "Ne zaman satar"]} rows={ACCOUNTS} />
            </Section>

            <Section title="3. Ana kural bir hisseyi nasıl bulur?" note="Her adım bir öncekinden kalanları eler. Ana sayfadaki kart bu elemenin sonucunu gösterir.">
                <Table head={["Adım", "Ne bakılır"]} rows={FIND.map(([a, b], i) => [`${i + 1}. ${a}`, b])} />
            </Section>

            <Section title="4. Hangi sayfa ne işe yarar?">
                {PAGES.map(([group, rows]) => (
                    <div key={group} style={{ marginBottom: 8 }}>
                        <div style={{ padding: "10px 10px 2px", fontSize: "0.78rem", fontWeight: 800, color: "var(--accent)" }}>{group}</div>
                        <Table
                            head={["Sayfa", "Ne işe yarar"]}
                            rows={rows.map(([href, label, what]) => [
                                <Link key={href} href={href} style={{ color: "var(--accent)" }}>{label}</Link>,
                                what,
                            ])}
                        />
                    </div>
                ))}
            </Section>

            <Section title="5. Geçmiş test ne dedi?" note="Kurallar iki ayrı dönemde, 10.000 $ ile sınandı. Parantez içi en büyük düşüştür.">
                <Table
                    head={["", "2016–2020", "2021–2026"]}
                    rows={[
                        ["Ana kural", "+%36 (−%21)", "+%64 (−%23)"],
                        ["Sıçrama hesabı (tek başına)", "+%12 (−%17)", "+%66 (−%17)"],
                        ["Endeks (SPY) al-tut", "+%102", "+%99"],
                    ]}
                />
                <p style={{ margin: "10px 10px 6px", fontSize: "0.8rem", lineHeight: 1.6, color: "var(--text-secondary)" }}>
                    Hiçbir kural endeksi geçmedi. İki hesabın kârı da dönem başına yaklaşık 5 büyük işlemden geldi; onlar olmadan sonuç ekside.
                    Gerçek kanıt canlı işlemlerden gelecek: ana sayfadaki “Kural testteki gibi davranıyor mu?” kartı 20 kapanmış işlemden sonra kıyaslamaya başlar.
                </p>
            </Section>
        </div>
    );
}
