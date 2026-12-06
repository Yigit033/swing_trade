// Gölge kurallarının düz anlatımı — Gölge Sinyaller ve Hisse Sorgula sayfaları ortak kullanır.
/** Her kuralın düz anlatımı: ne arar, ne zaman alır, ne zaman satar. Kaynak: swing_trader/shadow/rules.py (PARAMS_*).
 *  Kural değişirse (yeni ön kayıt) burası ve "Nasıl çalışır?" sayfası birlikte güncellenir. */
export type Rule = {
    short: string; family: string; finds: string; buys: string; sells: string; past: string;
    hold?: number;        // süreli çıkış: en çok bu kadar seans tutulur
    maxHold?: number;     // kazananı tutan kural: kârdaysa en çok bu kadar seans
    money?: boolean;      // bu kuralın paralı sanal hesabı da var (Midas Emirleri)
};
const SAME_EXIT = "Stop: sinyal gününün en düşüğü (alışın en çok %8 altı). Stop olmazsa kapanış 50 günlük ortalamanın altına inince ertesi açılışta. Süre sınırı yok.";
export const RULES: Record<string, Rule> = {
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
    PBK: {
        short: "Geri çekilme dönüşü", family: "Büyüyen şirket",
        finds: "Satışı büyüyen şirket (en az 300 milyon $) yükselen eğilimde. Zirvesinden en az %8 geri çekilip 50 günlük ortalamasına yaklaştı, sonra normalden yüksek hacimle bir önceki günün en yükseğinin üstünde kapandı.",
        buys: "Ertesi açılışta; yalnız piyasa yükselişteyken.",
        sells: SAME_EXIT, past: "−%16 / +%23",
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
    DIP: {
        short: "Panik dibi", family: "Düşeni alan (dev şirket)", hold: 10,
        finds: "Dev şirket (en az 10 milyar $) uzun vadede yükselişte (200 günlük ortalamasının üstünde) ama son günlerde sert satıldı (2 günlük RSI 5'in altında).",
        buys: "Ertesi açılışta, her piyasada. Büyüme şartı yok.",
        sells: "Kapanış 5 günlük ortalamanın üstüne çıktığı gün, o kapanışta; en geç 10. seansın kapanışında. Stop: alışın %15 altı.",
        past: "−%60 / −%100 (kazanç emir ücretini karşılamadı)",
    },
};
// Güçleneni alan kurallar önce; zayıflayanı alan iki kural (PBK, DIP) 6 Aralık 2026'da eklendi (Ek AH).
export const RULE_ORDER = ["GRW", "GRWA", "THR", "SML", "PBK", "H6", "H6S", "H6SR", "H5", "H4", "MOM", "DIP"];
export const ruleName = (code: string) => RULES[code]?.short ?? code;
