# Lab v3 — Canlı Ürünün Birebir Replikası + Ön Kayıtlı Alternatifler

**22 Kasım 2026.** Production kodu ve production DB değiştirilmedi. Kod: [lab/](lab/).
Ön kayıt: [lab/PREREGISTRATION.md](lab/PREREGISTRATION.md), SHA256
`1cd64f8aac6a3dc47058d0b3a53c339e318e18dc1a54769c45c380c44a5370b9`. Bu dosya sonuçlardan
önce yazıldı; parametreler sonradan değiştirilmedi.

> **Düzeltme ve güncelleme (24 Kasım 2026 — Ek R).** Bu rapordaki evren emülasyonu, sonradan bölünen ya da
> birleşen hisselerde o günün fiyatını ve piyasa değerini yanlış hesaplıyordu. H6S'nin 2021–26 sonucu
> (+66%) bu kusurdan geliyordu: kârın %76'sı canlı ürünün asla alamayacağı tek bir işlemdi (AMC, gerçek
> fiyat 3 $). **Düzeltilmiş veriyle H6S 2021–26'da −30%, hiç kullanılmamış 2016–2020'de −56% (IWM +98%).**
> Ek A–Q'daki rakamlar düzeltilmemiş evrenle üretildi ve yeniden hesaplanmadı; oradaki olumlu bulgular
> kanıt sayılmamalı. Gölgedeki iki bilgi sinyali (H4, H5) de düzeltilmiş evrende iki dönemde sınandı ve
> **KALDI** (Ek S): hiçbiri havuzu anlamlı biçimde yenmiyor, hiçbiri endeksi geçmiyor. Büyük ve likit hisselerde
> denenen iki farklı türden fikir (aylık lider rotasyonu ve panik dipleri) de **KALDI** (Ek T). Geçmiş veri
> üzerindeki strateji arayışı kapatıldı: sınanan hiçbir strateji iki dönemde de endeksi geçemedi. Lider
> rotasyonu, kullanıcı kararıyla ve gerçek para olmadan yalnız gölge ileri testte izleniyor (Ek U).

## 1. Kısa sonuç

**Bugünkü canlı ürün, 2021–2026 boyunca maliyet sonrası para kaybettirirdi. Aynı
günlerde rastgele hisse almaktan da iyi değil.** Ön kayıtlı üç alternatif strateji
de kriterleri geçemedi. Bu veriyle günlük-bar, long-only, fiyat/hacim tabanlı
small/mid-cap swing stratejisinde kanıtlanabilir bir edge bulunamadı.

| Strateji | İşlem | Net ort. (50 bps) | Medyan | Win | PF | Havuza göre fark (95% CI) | Portföy (%10/işlem) | Max DD | Terfi |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| **H0 canlı ürün** | 345 | **−0.46%** | −0.54% | 46% | 0.87 | −0.18 [−1.16, +0.74] | **−18.7%** | −28.6% | ❌ |
| H1 gap-and-hold | 2,337 | −1.68% | −5.49% | 32% | 0.78 | −1.36 [−2.27, −0.50] | −95.7% | −96.3% | ❌ |
| H2 trend içi RSI2 dönüşü | 14,145 | −0.21% | +0.59% | 59% | 0.89 | +0.08 [−0.06, +0.21] | −60.5% | −63.5% | ❌ |
| H3 52-hafta zirvesi + RS | 1,702 | −0.52% | −4.79% | 42% | 0.92 | −0.29 [−1.18, +0.65] | −69.6% | −71.2% | ❌ |

Aynı dönemde al-tut getirisi: **IWM +42%, IJR +57%, SPY +102%**.

> **Düzeltme (Ek D1, 22 Kasım 2026):** lab'ın bilanço tarihleri H0 sinyallerinin %31'inde
> (168/539) indirme hatası yüzünden boştu; bilanço kapısı bu sinyallerde çalışmamıştı. Kapı
> düzgün çalışınca **H0: 331 işlem, net −0.24%/işlem, havuz farkı +0.00 [−0.97, +0.97],
> portföy −11.8%, max DD −22.3%.** Sonuç değişmiyor: ürün maliyet sonrası kaybettiriyor ve
> endeksin çok gerisinde.

H0 canlı pozisyon boyutuyla (10.000$ hesap, işlem başı ortalama 1.396$) 6 yılda
**brüt +1.297$, 50 bps maliyetle −1.111$**. Paper trading maliyet kesmediği için
ekranda hafif kârlı görünebilir; gerçek işlem maliyeti bu sonucu tersine çevirir.

**Sonuçlar iyimser tarafta.** Evren bugün listede olan hisselerden oluşuyor; 2021–2026
arasında delist olan hisseler yok (survivorship). Gerçek sonuç daha kötü olur. Havuz
farkı bu yanlılığın bir kısmını nötrler.

## 2. Replikanın canlıya sadakati (ölçüldü)

Replika, production fonksiyonlarını doğrudan çağırıyor: `regime_from_spy_close`,
`SmallCapEngine.scan_stock`, `effective_scan_thresholds`, `auto_entry_capacity`,
tracker onay matematiği (birim testle canlı tracker'a eşitlendi) ve
`execution.evaluate`. Ayarlar, canlı Supabase yamasının 11 Ekim kopyası.

22 kayıtlı canlı tarama günüyle karşılaştırma ([lab/parity.py](lab/parity.py)):

| Katman | Sonuç |
|---|---|
| Finviz evren emülasyonu | recall %88.8, precision %90.3 |
| Motor kararı (aynı hisse, aynı gün) | **%98.3** aynı (1.296/1.319) |
| Kalite skoru | medyan fark **0.0**, %95.5'i ±2 puan içinde |
| Son aylardaki gerçek canlı işlemler | KYMR, ASST, SAIC, SEI replikada da aynı günlerde seçiliyor |

Bilinen sapmalar: geçmiş Finviz cap verisi yok (yfinance hisse sayısı × fiyat ile
yaklaşık), bilanço tarihleri yfinance (sinyal hisselerinin 415/418'inde mevcut),
delist hisseler yok, fill'ler günlük OHLC varsayımı.

## 3. Para nereye gidiyor (H0, tanı amaçlı; strateji değişikliği gerekçesi DEĞİL)

| Kırılım | n | Net ort. | Toplam net katkı |
|---|---:|---:|---:|
| STOPPED | 75 | −11.74% | −881 puan |
| TIMEOUT | 224 | +2.30% | +515 puan |
| TRAILED | 41 | +1.10% | +45 puan |
| TARGET | 5 | +32.2% | +161 puan |
| RVOL thrust pathway | 222 | −0.72% | −160 puan |
| VCE pathway | 123 | 0.00% | 0 puan |

- T1'e yalnızca işlemlerin **%7.8'i** ulaşıyor; ortalama R **+0.05**. Stop'a değen
  işlemler ortalama −%11.7 kaybediyor (2.5×ATR, %14–16 tavan). Kazananlar hedefe
  değil, çoğunlukla süre dolunca küçük kârla çıkıyor.
- 6 yılın 3'ünde net negatif (2021 −1.87%, 2022 −3.17%, 2025 −1.46%).
- Bu kırılımlar sonuç görüldükten sonra yapıldı. Bunlara bakıp eşik veya stop
  ayarlamak yeniden curve-fit olur. Ancak yeni ön kayıtla, ayrı veride test edilebilir.

## 4. Bu çalışmada bulunan production hataları

| # | Hata | Etki |
|---|---|---|
| 1 | Finviz `Overview` görünümünde **Float sütunu yok**. `get_ticker_metadata` her hisse için `floatShares=0` döndürüyor. | Kalite skorunun %25 ağırlıklı float bileşeni canlıda **sabit 5 puan**; float hiç ayırt etmiyor. Kayıtlı taramalarla doğrulandı: skor farkları tam float bant adımlarıydı. |
| 2 | `market_calendar` 2025-01-09'u (ulusal yas günü, NYSE kapalı) işlem günü sayıyor. | O gün açık olan pozisyonlar `REVIEW_REQUIRED: MISSING_SESSION` ile donar. Geçmiş, ama takvim tablosu eksik. |
| 3 | `smallcap_backtest.py` canlıyı ölçmüyor: RSI kapısını VCE'ye de uyguluyor, `rank_score` yerine `quality_score` ile sıralıyor, canlıda olmayan tip-özel eşikler kullanıyor, `scan_stock`'a rejim geçirmiyor, sahte cap/float sabitleri kullanıyor. | Bu motorla alınan geçmiş kararlar canlı ürünü yansıtmıyordu. |

Hiçbiri bu çalışmada düzeltilmedi (production'a dokunulmadı).

## 5. Tekrar üretim

```text
python lab/fetch_ohlcv.py                      # 5.237 hisse, 2020-06 → 2026-11-20
python lab/fetch_facts.py <tickers>            # hisse sayısı/ülke/float; --earnings
python lab/h0_signals.py --universe recorded   # parite girdisi
python lab/parity.py
python lab/h0_signals.py --universe emulated   # 154.878 tarama, 539 sinyal
python lab/h0_sim.py                           # seçim + onay + production çıkışı
python lab/challengers.py
python lab/evaluate.py                         # output/lab/report.json
python -m pytest tests/test_lab_v3.py          # 10 test (onay paritesi dahil)
```

---

## Ek A — Bilgi tabanlı swing sinyalleri (H4, H5)

Ön kayıt: `lab/PREREGISTRATION.md` Ek A (SHA256 `4c055d62…`). Veri indirilmeden önce yazıldı.
Kod: [lab/info_signals.py](lab/info_signals.py).

| Strateji | İşlem | Net ort. | Havuza göre fark (95% CI) | Pozitif yıl | Portföy | Max DD | Terfi |
|---|---:|---:|---|---:|---:|---:|---|
| H4 içeriden alım kümesi (SEC Form 4, 2021–2026Q1) | 935 | +0.23% | +0.19 [−0.53, +0.94] | 3/6 | −7.7% | −41.9% | ❌ |
| H5 bilanço sürprizi + pozitif tepki | 6,678 | −0.26% | **+0.27 [−0.02, +0.57]** | **5/6** | −51.1% | −62.8% | ❌ |

- **İkisi de havuzu brüt olarak yeniyor** (H0–H3'te yalnız H2 marjinal yeniyordu), ama fark
  (0.2–0.3 puan) 50 bps işlem maliyetinden küçük. Sonuç maliyet sonrası negatif.
- H5 en tutarlı sinyal: 6 yılın 5'inde havuzu geçti, CI alt sınırı −0.02 (sınırda).
- Portföyde nakit kısıtı yüzünden alınabilen işlemlerin ortalaması daha kötü
  (H4 −0.36%, H5 −0.73%). Avantaj kırılgan; hangi işlemin alındığına bağlı.
- Sonuç görüldükten sonra yapılan duyarlılık analizi (kanıt değil): H4 + ürünün mevcut BEAR
  giriş yasağı → net +0.75%, fark +0.42 [−0.41, +1.21], portföy yine −18%.
- Veri notu: SEC setinde birkaç hatalı fiyat girişi var (ör. 7 trilyon dolarlık "alım"). Kural
  gereği temizlenmedi; temizlenince sonuç değişmiyor (+0.24%).

---

## Ek B — Üç production hatasının düzeltilmesi (2026-11-22)

### B1. Float (ön kayıt Ek B ile karar verildi)

Düzeltmenin yönü sonuç görülmeden yazılan kuralla ölçüldü: aynı canlı replika, tek fark
`scan_stock`'a gerçek (yaklaşık zaman-noktası) float verilmesi.

| | İşlem | Net/işlem (50 bps) | Havuza göre fark | Portföy | Max DD |
|---|---:|---:|---|---:|---:|
| Bugünkü (float bilinmiyor) | 345 | −0.46% | −0.18 [−1.16, +0.74] | −18.7% | −28.6% |
| H0F: float çalışıyor | 305 | **−0.97%** | −0.72 [−1.95, +0.50] | **−29.3%** | **−42.7%** |

Gerçek float ürünü kötüleştiriyor; kurala göre float skora **bağlanmadı**. Kod artık bunu
açıkça yapıyor: `scoring.calculate_quality_score` float girdisini yok sayıp sabit nötr ham
puanı kullanıyor (seçim bugünküyle birebir aynı, kalibre eşikler korunuyor). Yan etki olarak
iki tutarsızlık kapandı: `/lookup` yfinance float'ıyla farklı skor üretiyordu, backtest modu
45M sahte float uyduruyordu (canlıdan +6.25 puan).

### B2. Takvim

`market_calendar` tek seferlik NYSE kapanışlarını (2012 Sandy ×2, 2018-12-05, 2025-01-09)
içeriyor. Ayrıca NYSE kuralı açık hale getirildi: 1 Ocak Cumartesi ise önceki Cuma açık.
Testler yeni kodda geçiyor, eski kodda kırılıyor (negatif kontrol).

### B3. Backtest motoru canlıyı ölçüyor

`smallcap_backtest.py` yeniden yazıldı; her adım canlının kendi fonksiyonunu çağırıyor:
onay `tracker.confirm_entry_levels`/`gap_percent` (tracker'dan çıkarıldı, canlı da bunu
kullanıyor), çıkış `execution.evaluate`, seçim `select_scan_signals` (canlı tarayıcı da bunu
kullanıyor), kapasite `auto_entry_capacity`, rejim 1 yıllık SPY geçmişiyle. Canlıda karşılığı
olmayan kurallar silindi: VCE'ye uygulanan RSI kapısı, kalite sıralaması, tipe özgü tabanlar,
EMA trend filtresi, Tip C açılış kontrolü, %7 stop tabanı, swing-low stop, drawdown
duraklatması, 2 kayıptan sonra kalıcı yasak, 45M sahte float. 13 ölü ayar modelden, kayıtlı
yamanın budama listesinden ve Ayarlar sayfasından kaldırıldı. Backtest sayfası varsayılan
olarak "canlı ürünle birebir" çalışıyor (manuel kısıtlar isteğe bağlı).

Doğrulama: aynı 16 hisse, 2026-06 → 11: KYMR, ASST, SEI işlemleri lab replikasıyla aynı
giriş, stop, çıkış günü ve getiri (fark yalnız 5 bps slippage). İlk denemede ASST bir gün
kayıktı; kök neden backtest'in rejimi 7 aylık SPY geçmişiyle (canlı: 1 yıl) hesaplamasıydı.
Düzeltildi ve regresyon testi eklendi.

### Yeni bulgu: bilanço kapısı veri hatasında açık kalıyor (Ek D1'de DÜZELTİLDİ)

Canlı SAIC işlemi (sinyal 2026-08-31) bilanço gününde açıldı: SAIC 31 Ağustos 07:00 ET'de
açıkladı, kural 0–3 gün içindeki bilançoyu reddetmeli. `filters.check_earnings`, yfinance
boş/hatalı döndüğünde "geç" diyor (fail-open). Lab'ın SAIC bilanço dosyası da boştu, bu yüzden
replika canlıyla aynı davranışı gösterdi. Bugünkü veriyle backtest SAIC'i doğru şekilde reddediyor.
Düzeltme (yeniden deneme ya da fail-closed) ayrı bir karar.

## Ek C — H4 / H5 gölge modu (ileri test)

`swing_trader/shadow/` (kurallar, veri, defter, koşucu, rapor), `api/routers/shadow.py`,
`/shadow` sayfası, `.github/workflows/shadow-run.yml` (NY gece yarısından sonra, açılıştan önce:
05:15/06:15/07:15 UTC. 2026-11-23'e kadar 11:15/12:15 UTC'ydi; GitHub cron'u 0.4–7.6 saat geç
başlattığı için kararlar açılıştan sonraya kayıp `late_decision` olacaktı, ilk gün yakalandı.
Pencere `swing_trader/tests/test_shadow_schedule.py` ile kilitli. 2026-11-23'ün iki cron'u hiç
tetiklenmediği için ikinci, bağımsız tetik eklendi: Daily Run bitince zincirleme koşu (NY gece yarısını
bekler). Yedekler `?if_needed=true` ile yalnız eksik/hatalı koşuyu tekrarlar; `/shadow` sayfası koşu
sağlığını gösterir — kaçırılan seans kırmızı uyarı olur, ileri test sessizce gün kaybetmez).
Ana ürünün işlemlerinden ayrı `shadow_*` tabloları; gerçek para yok; terfi otomatik değil.
Kurallar ve terfi kapısı (F1–F4) `lab/PREREGISTRATION.md` Ek C'de, sonuç görülmeden yazıldı.
`PARAMS_SHA256` değişirse koşucu yeni sinyal üretmeyi durdurur.

Lab paritesi (production kural fonksiyonları, lab verisi üzerinde):

| Kontrol | Sonuç |
|---|---|
| H5 işlemleri (400 rastgele) | giriş/çıkış günü, fiyatı, nedeni birebir |
| H4 işlemleri (250 rastgele) | birebir |
| H5 olayları (300 hisse) | aynı küme |
| H4 olayları (tümü, 6.013) | aynı küme |

Not: SEC verisinde bazı semboller parantezli ("(CALX)"). Lab bunları evren dışı saydı;
ön kayda sadakat için production da aynısını yapıyor.

---

## Ek D — Bilanço kapısı düzeltmesi (D1) ve büyük hisse deneyi (D2)

Ön kayıt: [lab/PREREGISTRATION.md](lab/PREREGISTRATION.md) Ek D, sonuçlardan önce yazıldı
(SHA256 `fe4614b7d1c68993e97063eeae7f3a3a20499339c1a12ecf34379f17237e3b59`). Sonradan eklenen
**D1 notu** etiketli bir sapmadır (aşağıda); notla birlikte dosyanın SHA256'sı
`3d5979d80dbafc21968a3517ed6b23761fb489debbffd315a70554872fa35c9d`.

### D1 — Bilanço kapısı

**Veri hatası (sonuç kısmen görüldükten sonra bulundu, ön kayda etiketli not olarak yazıldı).**
`output/lab/earnings` dosyalarının 130'u indirme sırasında Yahoo kısıtlamasıyla boş yazılmıştı;
H0 sinyallerinin 168/539'unda kapı veri yokluğundan geçiyordu. Aynı fonksiyonla çekilmiş
`earnings_full` dosyaları ortak 1.281 hissede birebir aynı tarihleri veriyor (0 uyuşmazlık);
lab artık boş dosyada ona düşüyor. Canlı SAIC'in "replikada da aynı" çıkması bu iki ayrı veri
hatasının çakışmasıydı.

| Onarılmış veri | İşlem | Net/işlem (50 bps) | Havuz farkı (95% CI) | Portföy | Max DD |
|---|---:|---:|---|---:|---:|
| **H0** kapı çalışıyor (veri yoksa geç) | 331 | **−0.24%** | +0.00 [−0.97, +0.97] | **−11.8%** | −22.3% |
| H0EC veri yoksa ret (düzeltme) | 328 | −0.31% | −0.04 [−1.02, +0.91] | −13.6% | −23.9% |
| H0E0 kapı kapalı (çeldirici) | 356 | −0.46% | −0.17 [−1.17, +0.80] | −19.1% | −29.2% |
| *Onarımsız H0 (Lab v3 ilk rapor)* | 345 | −0.46% | −0.18 [−1.16, +0.74] | −18.7% | −28.6% |

**Karar (ön kayıtlı kural):** kapı kapalıyken sonuç her iki ölçütte de kötü → kapı para
kazandırıyor (+0.22 puan/işlem, +7 puan portföy) → fail-closed düzeltmesi uygulandı. H0EC
yalnız 5 sinyali etkiliyor (3 işlem), karar ölçütü değil.

**Float kararı yeniden kontrol edildi:** onarılmış veriyle H0F 294 işlem, net −0.73%, portföy
−23.4% (H0: −0.24%, −11.8%) → gerçek float yine kötü, Ek B kararı geçerli.

**Production düzeltmesi** (`filters.check_earnings`, `data/earnings_calendar.py`):

| Durum | Eski | Yeni |
|---|---|---|
| Hissenin tarihleri yakında bilanço gösteriyor | ret | ret |
| Hissenin tarihleri boş/hata, takvim bilanço gösteriyor (SAIC) | **geç** | ret |
| İkisi de bilinmiyor | **geç** | ret (sebep: "Earnings date unverified") |
| Biri biliniyor ve yakında bilanço yok | geç | geç |
| Beklenmedik hata | **geç** | ret |

Takvim tarama başına bir kez çekiliyor (canlı deneme: 335 şirket, 1.9 sn); hisse başına süre
değişmedi. Ürünün backtest'i bilanço verisi olmayan hissenin sinyalini eliyor ve sayıyor
(`skip_earnings_unknown`). Açık liste veren çağıranlar (discovery, lab, testler) değişmedi.
Testler: `swing_trader/tests/test_earnings_gate.py` (21); eski kodda SAIC durumu "geç" veriyor.

### D2 — Büyük hisseler (≥10B$, 10 bps maliyet, SPY kıyası)

Havuz L: günde ortalama 665 hisse (1.218 farklı). Eksik 30 bilanço dosyası (hepsi 250$ üstü
hisseler) bir kez indirildi; 2 yeni halka arz hâlâ boş, dışlandı.

| 2021–2026 | H4L içeriden alım | H5L bilanço sürprizi |
|---|---:|---:|
| İşlem / ay | 340 / 63 | 3.474 / 71 |
| Brüt ortalama | +0.65% | +0.25% |
| Net 10 / 20 / 50 bps | +0.55 / +0.45 / +0.15% | +0.15 / +0.05 / −0.25% |
| Aynı giriş-çıkışta SPY | +0.56% | +0.61% |
| Havuz L farkı (95% CI) | +0.32 [−0.58, +1.28] | −0.05 [−0.36, +0.27] |
| En iyi %5 çıkarılınca (10 bps) | −0.68% | −1.18% |
| Pozitif fark yılı | 3/6 | 3/6 |
| Portföy %10/işlem (10 bps) | +22.4% (DD −18.7%) | −23.5% (DD −37.9%) |
| SPY al-tut, aynı dönem | +103.7% | +95.3% |
| Kriter | P2, P3, P4 ❌ | P2, P3, P4, P6 ❌ |

**Sonuç: edge bulunamadı.** Ön kayıttaki karşı argüman doğru çıktı: düşük maliyet işe yaramıyor
çünkü edge büyük hisselerde kayboluyor. H4L'nin pozitif getirisi aynı günlerdeki SPY getirisine
eşit (piyasa betası) ve birkaç büyük kazançtan geliyor. Ön kayıt gereği parametre taraması yok,
gölge moda eklenmedi.

Tekrar üretim: `python lab/h0_sim.py --earnings {live,closed,off}` → `python lab/d1_eval.py`;
`python lab/info_signals.py H4 H5 --pool large` → `python lab/d2_eval.py`.

---

## Ek E — Pipeline tanısı: hangi katman para kazandırıyor? (22 Kasım 2026)

**Tanı.** Sonuçlar görüldükten sonra yapıldı; buradaki bulgulara bakıp ayar değiştirmek eğri
uydurma olur (yeni ön kayıt + görülmemiş veri gerekir). Kod: [lab/pipeline_audit.py](lab/pipeline_audit.py).

Ölçü: sinyal günü d → d+1 açılışta al, d+8 kapanışta sat (canlı ortanca tutuş 8 seans); aynı
günkü havuz ortalamasına göre **fark** (puan, maliyet hariç). Bir katman işe yarıyorsa elediği
hisseler geçirdiklerinden kötü gitmeli.

| Katman | Geçen n | Geçen fark | Elenen n | Elenen fark | Yorum |
|---|---:|---:|---:|---:|---|
| Canlı evren (Finviz emülasyonu) | 154.431 | **+0.14** [+0.05, +0.23] | — | — | küçük ama gerçek |
| Sert filtreler (fiyat/cap/dolar hacim) | 146.131 | +0.15 | 8.300 | −0.08 | doğru yönde |
| Tetik (VCE / RVOL) | 7.796 | **+0.46** | 138.335 | +0.13 | +0.33 değer |
| Swing onayı | 6.974 | +0.52 | 822 | −0.08 | doğru yönde |
| RSI kapısı | 5.132 | +0.49 | 1.842 | +0.60 | etkisiz |
| Weinstein aşama kapısı | 3.582 | +0.32 | 1.550 | **+0.89** | **ters yönde** (iyileri eliyor) |
| Kalite eşiği | 539 | +0.49 | 3.043 | +0.29 | zayıf |
| Bilanço kapısı | 478 | +0.08 | 61 | +3.71 [−0.4, +8.1] | belirsiz* |
| Rejim eşiği + top N | 375 | −0.14 | 103 | +0.88 | ters yönde |
| Kapasite / aynı hisse / cooldown | 351 | −0.10 | 24 | −0.71 | gürültü |
| Gap filtresi | 328 | +0.15 | 23 | −3.69 | doğru yönde |

Ters/etkisiz bulguların hiçbiri istatistiksel olarak anlamlı değil; yön bilgisi olarak okunmalı.
*Bilanço kapısı: tam sistemde (D1) +0.22 puan/işlem kazandırdı, ama elediği 61 sinyal tek başına
iyi gitti; değeri belirsiz, kural kararı (ön kayıtlı) geçerli.

**Huninin sonunda açılan işlemler havuzu 8 seansta ancak +0.15 puan geçiyor; 50 bps maliyet
bunun 3 katı.** Edge'in neredeyse tamamı evren seçimi ve tetikte; sonraki katmanlar eklemiyor.

**Çıkış motoru** (aynı 331 giriş, brüt ortalama): gerçekleşen **+0.26%**; stop/hedef olmadan
8 seans tutmak +0.48%, tip süresi kadar tutmak +0.49%. Stop'lanan 69 işlem −10.96% (sabit
tutuşta −9.45%), trail'lenen 39 işlem +1.91% (sabit tutuşta +5.22%); 5 hedef işlemi +32.7%
(sabit +16.4%). Çıkış mekanizması işlem başına ~0.2 puan kaybettiriyor.

**Kalite skoru sıralama yapmıyor** (8 seans fark): <60 +0.76, 60–70 +0.26, 70–78 +0.21,
78–82 −0.46, 82–86 +2.24, 86+ +0.14 — tekdüze değil. (Eski "Q80+ çok daha iyi" bulgusu kusurlu
backtest'le ölçülmüştü.)

**Tetik yolu:** VCE +1.62 [−1.3, +4.3] (211 sinyal), RVOL −0.24 [−1.4, +1.0] (328 sinyal). VCE
yönü iyi ama kanıtsız; RVOL değer katmıyor. **Yıllar:** −0.6, +2.7, +2.8, −0.8, −2.0, +2.5 —
kararsız.

**Ürün ölçüm sorunu:** paper trading işlem maliyeti düşmüyor (yalnız stop gap kayması); ekrandaki
kâr/zarar brüt, gerçek paradan işlem başına ~0.5 puan iyimser.

---

## Ek F — H6 "Sade VCE" ve bu turun production düzeltmeleri (22 Kasım 2026)

### F1. Canlı evren bozuktu: ürün Finviz yerine bayat statik listeyi tarıyordu

| Dönem | Production'daki finvizfinance | Sonuç |
|---|---|---|
| 11 Eki deploy'u → bugün | 1.5.0 | Finviz sitesini değiştirince (Kasım başı; kütüphane 10 Kasım'da uyum sağladı) sorgular **hata vermeden boş** döndü → evren sessizce 234 hisselik statik liste |
| 22 Kas deploy'ları | 1.7.1 (sürüm sabit değildi) | Kütüphane yeni siteyi okuyor ama bizim Temmuz yamamız tablo okuyucusunu ezip **her sorguyu** düşürdü → yine statik liste |

Statik liste ölçülmüş canlı evren değil; delist olmuş hisseler (GATO, JNPR, SLCA…) bile içinde.
Kasım'daki canlı paper işlemleri büyük olasılıkla bu listeden geldi. Kesin başlangıç tarihi Fly
loglarında ("Finviz returned only 0 tickers") görülebilir; burada doğrulanmadı.

**Düzeltme:** yama sürüme duyarlı (yeni kütüphanede kütüphanenin kendi okuyucusu; ticker'lar doğrulanıyor),
`finvizfinance==1.7.1` sabitlendi, Finviz'den hiç hisse gelmezse tarama **durur**
(`universe_unavailable`, arayüzde kırmızı uyarı; otomatik tarama tekrar dener). Gerçek veriyle
doğrulandı: 20 Kasım evreni Finviz'den hatasız geldi.

**Açık konu (değiştirilmedi):** Finviz 30'dan az hisse döndürdüğünde (20 Kasım: 18) evren statik
listeyle birleştiriliyor (`min_finviz_tickers_skip_static_merge`). Durgun günlerde taranan evrenin
çoğu ölçülmemiş statik liste oluyor. Lab replikası bu birleşimi içermiyor; ölçülmeden değiştirilmedi.

### F2. Ekrandaki kâr/zarar maliyetsizdi

Paper fiyatları maliyet içermiyor. Performans ve ana sayfa artık **net** (maliyet sonrası) sonucu
ana rakam olarak gösteriyor; brüt alt bilgi. Maliyet tek ayardan: `slippage_bps_per_side`
(backtest de aynısını düşer). Varsayılan 5 → **10 bps/kenar** (önceki proxy ölçümü gidiş-dönüş
~0.19 puan; 5 ölçümsüzdü). Canlıdaki kayıtlı ayar yaması 5'i sabitliyorsa Ayarlar'dan değişir.

### F3. H6 — sade VCE rakibi (ön kayıt Ek F, sonuçtan önce)

Canlı ürünün en küçük çekirdeği: canlı evren + sert filtreler + bilanço kapısı + VCE tetiği, giriş
ertesi açılış, 8. seans kapanışında çıkış. RVOL, RSI, Weinstein, skor, rejim, top N, gap, stop yok.

**Lab sağlık kontrolü (etiketli in-sample — fikir bu veriden çıktı, karar DEĞİL):**

| 2021–2026 | H0 canlı ürün | H6 sade VCE |
|---|---:|---:|
| İşlem (ay) | 331 | 2.066 (70) |
| Net/işlem 50 bps / 20 bps | −0.24% / — | **+0.10% / +0.40%** |
| Havuz farkı (95% CI) | +0.00 [−0.97, +0.97] | +0.46 [−0.26, +1.23] |
| Pozitif fark yılı | — | 4/6 |
| Portföy %10/işlem (50 bps) | −11.8% | **−34.1%** |
| Max DD | −22.3% | **−75.6%** |

İşlem başına H6 daha iyi, portföy olarak çok daha kötü: stop ve rejim freni olmadan aynı anda çok
sayıda korelasyonlu işleme giriyor; 2022'de birlikte kaybediyor (yıl −3.18%/işlem). Ön kayıttaki
sağlık kuralı (brüt fark > 0) sağlandı → gölgeye alındı. Beklenti: F4 (DD < %35) büyük engel.

**Gölge:** `swing_trader/shadow` H6 adımı canlı ürünün kendi fonksiyonlarını çağırıyor; H4/H5
kilidi (`178c293e…`) değişmedi, H6 ayrı kilitli (`86a8947e…`). Production çıkış kuralı lab'daki
300 H6 işlemini birebir üretiyor. Gölge sayfası aynı dönemde canlı ürünün paper işlemlerini aynı
50 bps maliyetle yan yana gösteriyor. Kapı: ≥6 ay, ≥100 işlem, net > 0 (CI), portföy > IWM, DD < %35.

---

## Ek G — Durgun gün statik liste birleşimi (22 Kasım 2026)

Canlı evren, Finviz 30'dan az hisse döndürdüğünde statik listeyle birleşiyor. 2021–2026'da bu
günlerin oranı **%14** (201 gün). Ön kayıt Ek G (sonuçtan önce) karar kuralıyla ölçüldü.

| | Taranan | Sinyal | Sinyal oranı |
|---|---:|---:|---:|
| Durgun günlerde Finviz hisseleri | 3.616 | 19 | %0.53 |
| Durgun günlerde eklenen statik hisseler | 40.181 | **3** | %0.008 |

Statik hisselerin %30'u sert filtrede (büyük cap / yüksek fiyat / düşük hacim), %70'i tetikte
eleniyor: önceden süzülmemiş isimler neredeyse hiç kırılım vermiyor.

| | İşlem | Net/işlem (50 bps) | Portföy | Max DD |
|---|---:|---:|---:|---:|
| H0 (birleşimsiz) | 331 | −0.240% | −11.8% | −22.3% |
| H0S (canlı tasarım) | 333 | −0.236% | −11.7% | −22.6% |

**Karar (ön kayıtlı kural): birleşim kalıyor** — iki ölçüt de çok az yukarıda; pratik etkisi 6 yılda
2 işlem. Davranışı değiştirmeyen temizlik: statik listedeki **28 ölü hisse** (üç bağımsız yfinance
denemesinde veri yok: satın alınan/birleşen/iflas eden) çıkarıldı; sinyal üretemiyorlardı, her
taramada boşa istek ve hata üretiyorlardı. Liste 234 → 206.

---

## Ek H — Az işlenen kamu verisi: SEC başvuruları + FINRA açığa satış (22 Kasım 2026)

"Başkasının görmediği bilgi" yasal olarak ancak herkese açık ama az işlenen veridir. Ön kayıt Ek H
(veri indirilmeden önce). Veri: SEC EDGAR çeyreklik indeks 2020Q3–2026Q4 (~964 bin ilgili başvuru),
SEC CIK→ticker, FINRA günlük konsolide açığa satış (1.501 gün, 0 hata). 13D hedef şirket eşlemesi
başvuru başlıklarıyla doğrulandı (12/12).

| Hipotez | Ölçüm | Sonuç | Karar |
|---|---|---|---|
| **H7** ilk 13D (aktivist giriş) | 449 işlem, 71 ay | brüt −0.89%, net −1.39%/işlem, havuz farkı −0.95 [−2.78, +0.94], kazanma %40, portföy −47.9% (DD −51.8%) | ❌ P2–P6 |
| **H8** seyreltme filtresi (son 30 gün S-1/S-3/F-x/424B) | H0'da 539 sinyalin 70'i elendi | H0: net −0.24 → **+0.26%**, portföy −11.8 → **+2.9%**, DD −22.3 → −15.9 (a ✔) · elenenlerin 8 seans farkı +0.52 [−1.97, +3.74] vs kalanlar +0.64 (b ✘) · H6: net +0.10 → +0.11, portföy −34 → −44 | ❌ (b) |
| **H10** yoğun açığa satış filtresi (SVR5 üst %20) | H0'da 102 sinyal elendi | H0: net −0.24 → −0.47%, portföy −12.5% · elenenler +0.63 vs kalanlar +0.63 | ❌ (a, b) |

**Yorum.** Küçük hisselerde 13D sonrası fiyat düşüyor: hareketin büyüğü başvurudan önce yaşanıyor ve
küçük şirketlerde 13D'lerin çoğu aktivist değil finansman/kurtarma yatırımcısı. Açığa satış oranı
(FINRA TotalVolume konsolide hacim değil) bilgi taşımıyor. **H8 tek umut verici iz:** canlı üründe
belirgin iyileşme, ama elenen sinyaller tek başına kötü değil ve H6'da etkisi yok — iyileşme
büyük olasılıkla stop/seçim etkileşimi ve az sayıda işlemden (≈38) geliyor. Ön kayıtlı ikinci şart
bunu ayıklamak için konmuştu; production'a alınmadı. Geçerli test: ileri veri (yeni ön kayıt).

Tekrar üretim: `python lab/fetch_altdata.py` → `python lab/info_edgar.py build` →
`python lab/h0_sim.py --exclude output/lab/altdata/ex_{dilution,shortvol}.parquet` →
`python lab/info_edgar.py evaluate`.

---

## Ek I — Kıdemli swing trader denetimi (22 Kasım 2026)

Canlı ürün, profesyonel bir swing trader'ın kontrol listesine karşı kodda tek tek doğrulandı.

| Kural | Durum |
|---|---|
| Piyasa yönü: ayı piyasasında yeni alım yok, temkinli piyasada sınırlı | ✔ BEAR 0, CAUTION 1 |
| Her işlemde sabit risk (%1.5) + ATR stop (2.5×, tip tavanı) | ✔ |
| Bilanço öncesi alım yok | ✔ (Ek D1'de düzeltildi) |
| Likidite (≥5M$/gün) ve hacimli kırılım (RVOL ≥1.5) | ✔ |
| Gap ile kovalamama (+5 / −7) | ✔ |
| Kısmi kâr (T1'de 1/3) + iz süren stop + zaman stopu | ✔ |
| Doğru evren / dürüst (net) sonuç | ✔ (Ek F'de düzeltildi) |
| **Nakit sınırı (kaldıraç yok)** | ✘ → **düzeltildi** |
| **Hisse ihracı / seyreltme kontrolü** | ✘ → **işaret + ileri ölçüm eklendi** |
| Sektör yoğunlaşması sınırı | ✘ ölçülmedi (sıradaki) |
| Düşüş / kayıp serisi freni | ✘ ölçülmedi |

**Nakit sınırı.** BULL rejiminde eşzamanlı pozisyon sınırı yoktu ve nakit kontrol edilmiyordu. Lab
replikasında paper portföy zirvede 19 pozisyon / 28.401$ taşıyordu (10.000$ hesap, günlerin %3.4'ünde
hesap aşılıyor) — nakit hesapta (Midas) açılamaz işlemler. Gerçeklik şartı olarak uygulandı (sonuca
göre karar verilmedi): otomatik giriş ve backtest, açık + bekleyen + yeni tutar > hesap ise girmez.

| 10.000$ hesap, 2021–2026 | Önce | Nakit sınırıyla |
|---|---:|---:|
| Zirve bağlanan sermaye | 28.401$ | 9.930$ |
| Canlı lotla net | −470$ | −387$ |
| %10/işlem portföy / Max DD | −11.8% / −22.3% | −8.4% / −19.9% |

**Seyreltme kontrolü.** Tarama sonuçlarında son 30 günde S-1/S-3/F-x/424B başvurusu olan hisseye
"⚠ Hisse ihracı başvurusu" işareti (kapı değil — Ek H'de sağlamlık şartını geçemedi). Gölge raporu
canlı ürünün kapanan işlemlerini bu işarete göre ayırıyor: fark ileri veride sürerse filtre kapı olur.
Gerçek veri denemesi: ASTS (424B5, 17–18 Kas), IONQ (424B7, 13 Kas) yakalandı.

**Yan bulgu (düzeltildi).** SEC, olmayan dosyaya (federal tatilde günlük indeks, ör. 11 Kas Veterans
Day — NYSE açık) 404 yerine gzip'li S3 `AccessDenied` 403 döndürüyor. Gölge H4 günleri sırayla
işlediği için ilk SEC tatilinde kilitlenirdi; artık bu yanıt "dosya yok" sayılıyor, gerçek engeller
(hız sınırı) hâlâ hata olarak yükseliyor.

---

## Ek J — H6S "Profesyonel VCE": en güçlü aday (22 Kasım 2026)

Ön kayıt Ek J (H6R, sonuçtan önce) ve Ek J2 (H6S, H6R sonucu görüldükten SONRA, etiketli).
H6'nın tek eksiği profesyonel risk katmanıydı: piyasa freni ve stop.

| 2021–2026 (in-sample) | H0 canlı | H6 | H6R (SPY freni) | **H6S (IWM freni)** |
|---|---:|---:|---:|---:|
| İşlem | 331 | 2.066 | 1.522 | 1.145 |
| Net/işlem 50 bps | −0.24% | +0.10% | +0.39% | **+0.64%** |
| Havuz farkı (95% CI) | +0.00 | +0.46 [−0.26, +1.23] | +0.78 [−0.02, +1.65] | **+0.96 [+0.02, +1.97]** |
| %10/işlem portföy 50 bps | −11.8% | −34.1% | +13.6% | **+64.5%** (CAGR 8.9%) |
| … 20 bps | — | −7.4% | +48.9% | **+101.9%** (CAGR 12.7%) |
| Max DD | −22.3% | −75.6% | −51.2% | **−31.5%** |
| Kriter (P1–P6) | — | — | P2 P4 P5 P6 ✘ | **P3 P4 ✘** (yıl 3/6; en iyi %5 çıkarılınca negatif) |

Aynı dönem IWM al-tut +42%, SPY +102%.

**H6R → H6S neden?** H6R'nin −51% düşüşü 2021-01 → 2023-05'te: SPY +13.6% iken IWM −15.2%; işlemlerin
402/410'u SPY tabanlı rejimin "BULL" dediği günlerde açıldı. Küçük hisse alan sistemin freni küçük
hisse endeksine bakmalı. H6S'de 2022'de yalnız 4 işlem açıldı.

**Karar (ön kayıtlı):** tüm kriterleri geçmedi ama H0'dan açıkça iyi → **gölgede ileri test**
(`H6S`, kilit `47dfd9d0…`; H4/H5/H6 kilitleri değişmedi). Production çıkış kuralı lab'daki 300
H6S işlemini birebir üretiyor. Aynı IWM freni canlı replikaya (seçim/kapasite katmanında, yaklaşık)
uygulandığında da iyileşme var: net −0.26 → −0.18%, portföy −8.4 → −5.3%, DD −19.9 → −16.5%.
Canlı ürüne geçiş ön kayıt gereği ileri veride doğrulanırsa.

**Dürüst sınırlar:** VCE + 8 seans Ek E tanısından, IWM freni H6R sonucundan geldi → in-sample sayılar
iyimser. Kazanç büyük kazananlara bağımlı (P4). Survivorship. Karar F1–F4 ile ileri veride (~6 ay,
≥100 işlem).

---

## Ek K — Canlı paper ürün H6S'ye geçti (22 Kasım 2026, kullanıcı kararı)

| Katman | Eski kurallar (artık kontrol grubu) | **H6S (ana strateji)** |
|---|---|---|
| Sinyal | VCE + RVOL, RSI/Weinstein/swing kapıları, kalite eşiği, rejim tabanı, top N | Canlı evren + sert filtreler + bilanço kapısı + **yalnız VCE** |
| Piyasa freni | SPY rejimi: BEAR 0, CAUTION 1 | **IWM (küçük hisse) rejimi**: BEAR 0, CAUTION 1 |
| Boyut | %1.5 risk, tip tavanı | **Hesabın %10'u**, nakit sınırı (kaldıraç yok) |
| Giriş | Ertesi açılış, gap filtresi +5/−7, cooldown 5 gün | Ertesi açılış, **gap filtresi ve cooldown yok** (ölçülen kural) |
| Çıkış | 2.5×ATR stop, T1'de 1/3, T2, iz süren stop, tip süresi | **2.5×ATR felaket stop'u** veya **8. seans kapanışı** |

Uygulama: `paper_trades.strategy` ('H6S' / 'LEGACY'; eski satırlar boş = LEGACY), her stratejinin kendi
sanal hesabı (tekrar, cooldown, nakit, kapasite strateji bazında), `execution.evaluate` H6S'de hedef
ve trail atlar, onay H6S'de gap filtresi uygulamaz. Ayarlar → Otomatik tarama: "Ana strateji: H6S"
(kapatınca tek adımda eski kurallara dönüş), "Eski kurallar kontrol grubu". Performans sayfası
H6S / Eski kurallar / Tümü seçicisiyle ayrı gösterir; işlemlerde "H6S" / "Eski" rozeti.

---

## Ek L — H6S risk kuralları: sektör sınırı ve kayıp serisi freni (22 Kasım 2026)

Ön kayıt Ek L (sonuçtan önce; tek parametre seti). Karar: toplam getiri düşmeyecek VE düşüş artmayacak.

| H6S lab replikası, %10/işlem, 50 bps | İşlem (portföyün aldığı) | 6 yıl portföy | Max DD | Karar |
|---|---:|---:|---:|---|
| Taban | 1.145 (680) | +64.5% | −31.5% | — |
| **L1 sektör ≤ 2** | 681 (596) | **−6.8%** | −49.2% | ❌ eklenmedi |
| **L2 kayıp serisi freni** (3 zarar → yarım boyut) | 1.145 (715, 194 yarım) | **+67.1%** | **−29.9%** | ✅ **eklendi** |
| L1 + L2 | 681 (618) | +19.4% | −36.9% | ❌ |

**L1 neden kötü:** sınır 569 sinyali kesti ve işlem başı net +0.64 → +0.14%'e düştü. Bir sektör kırılım
verdiğinde hisseleri birlikte yükseliyor (sektör momentumu); sınır tam da en kazançlı kümeyi kesiyor.
**L2 neden iyi:** seri zararlar genelde piyasa ritminin bozulduğu dönemlere denk geliyor; yarım boyut
zararı küçültüyor, boşa çıkan nakit sonraki kazançlı işlemlere gidiyor (alınan işlem 680 → 715).

Canlı: `auto_scan.h6s_loss_streak_brake` (açık), kural `paper_trading/risk_rules.py`; geçmiş okunamazsa
temkinli taraf (yarım boyut). Midas Emirleri sayfası fren aktifken uyarı gösteriyor. Gölge H6S (donmuş)
frensiz devam ediyor → frenin ileri veride kontrolü.

## Ek M — Kâğıttan Midas'a: çıkış saati, boyutlama, gece boşluğu, boş nakit, gerçek ücret (22 Kasım 2026)

Ön kayıt Ek M (SHA256 `f359c1e4…`, 12:40Z, sonuçtan önce). Taban = canlı ürün (H6S + L2 freni).
Betik: `lab/execution_m.py` → `output/lab/m_execution.json`.

**Önce bir düzeltme (bulunan hata, örtbas yok):** lab portföyü bir günün kapanışında çıkan işlemin nakdini
aynı günün AÇILIŞINDAKİ girişe kullandırıyordu ve boyutu giriş günü kapanışıyla hesaplıyordu. Gün içi
gerçek sırayla taban **+67.1% → +54.7%** (max DD −29.4%). `lab/evaluate.portfolio` düzeltildi; önceki
eklerdeki portföy sayıları bu kadar iyimserdir (stratejiler arası kıyas aynı yanlılıkla yapıldığı için
sıralamalar değişmez). Ek L freni düzeltilmiş sırayla yeniden doğrulandı: frensiz +50.0% → frenli +54.7%,
DD eşit (−29.4%) → **geçiyor**.

| Ölçüm (6 yıl, $10K, %10/işlem, 50 bps) | İşlem başı net | Portföy | Max DD | Karar |
|---|---:|---:|---:|---|
| Taban (H6S + fren, düzeltilmiş sıra) | +0.64% | **+54.7%** | −29.4% | — |
| M1 çıkış 9. seans açılışında | +0.75% | +59.9% | **−35.1%** | ❌ DD 5.7 puan kötü (tolerans 1) |
| M2 eşit riskli boyut (r=%0.88, ort. tutar %8.7) | +0.64% | +44.1% | −22.9% | ❌ toplam düştü |
| M3 sinyal kapanışında giriş (gece boşluğu) | +0.16 puan | — | — | ❌ eşik +0.30 (kurmaya değmez) |
| M4 boş nakit | — | — | — | **kapatıldı — kullanıcı ilkesi: faiz yok** |

**Asıl bulgu — boş nakit:** hesap zamanın ortalama **%74'ünde nakitte**. Sinyaller kümelenerek geliyor: o
günlerde nakit yetmiyor (1.145 sinyalin ~480'i atlandı), diğer günler para boş duruyor. Faiz kullanıcı
ilkesiyle kapalı; boş nakit ancak swing işlemleriyle değerlendirilecek (açık iş).

**IWM kıyası (dürüst tablo):** aynı dönemde IWM fiyatı +46.6% (DD −31.9%). H6S (+54.7%) toplamda IWM'i
ancak az farkla geçiyor ve **farkın tamamı 2021–2023'ten** geliyor: 2021–23 H6S +50.8% / IWM +6.2%;
2024–26 H6S **+2.6%** / IWM +38.1%. Yani H6S'nin kazancı büyük ölçüde rejim freninin 2022 düşüşünden
kaçmasından geliyor; yükselen piyasada (2024–26) endeksin çok gerisinde kaldı. İleri test bunu çözecek.

**Gerçek Midas ücreti (sonradan, gerçeklik kontrolü):** Midas ABD işlemlerinde emir başına sabit **1.5$**
alıyor (getmidas.com/ucretler). 10.000$ hesapta 1.000$'lık pozisyonda gidiş-dönüş %0.30, fren yarım
boyutunda %0.60. Fren bu ücretle yeniden ölçüldü:

| Hesap, spread/kayma | Frensiz | Frenli | Fren kuralı (toplam ≥ VE DD ≤) |
|---|---|---|---|
| 10K$, 20 bps (canlı ayar) + 1.5$ | +60.1% / −28.9% | +63.2% / −28.1% | ✅ |
| 10K$, 50 bps + 1.5$ (kötümser) | +30.6% / −30.9% | +35.7% / −31.8% | DD 0.9 puan kötü |
| 25K$, 20 bps + 1.5$ | +73.0% / −28.4% | +76.7% / −26.4% | ✅ |
| 25K$, 50 bps + 1.5$ | +42.2% / −29.7% | +46.5% / −30.6% | DD 0.9 puan kötü |

Fren her senaryoda toplam getiriyi +3–5 puan artırıyor; DD etkisi ±1 puan içinde (gürültü) → korunuyor.
Hesap büyüdükçe sabit ücretin payı küçülüyor (25K$'da aynı strateji +11–14 puan daha fazla).

**Canlıya alınanlar (gerçeklik şartları, sonuca bakılmadan):**
- **Bileşik hesap:** H6S hesabı = başlangıç + kapanmış H6S işlemlerinin maliyet+ücret sonrası sonucu;
  pozisyon boyutu ve nakit sınırı bundan (`paper_trading/costs.account_equity`). Önceden sabit 10.000$'dan
  boyutluyordu — gerçek hesap böyle davranmaz.
- **Midas ücreti:** yeni ayar `commission_usd_per_side` (1.5$); net P/L (Performans), H6S hesabı ve
  backtest her emirde düşüyor (kısmi satış = 3. emir).
- **Emirler sayfası:** bileşik hesap, emir ücreti, boş nakit oranı.

**Kapananlar (tekrar önerme):** M1 (çıkış 9. seans açılışı — satış kapanışta kalıyor, Türkiye saatiyle
~24:00/yazın 23:00), M2 eşit riskli boyut, M3 kapanışta giriş.

## Ek N — 2024–26'da neden IWM'in gerisinde kaldık? (teşhis + çekirdek IWM denemesi)

Ön kayıt: `lab/PREREGISTRATION.md` Ek N (SHA256 `a7815903…`), betik `lab/core_n.py`, çıktı
`output/lab/n_core.json`. Taban = canlı ürün (H6S + fren), Ek M portföyü, 10.000$, Midas 1.5$/emir.

**N0 — teşhis (2024-01 → 2026-11, 50 bps + 1.5$):** portföy −8.5% / IWM +43.0%.

| Neden | Ölçüm |
|---|---|
| Para çoğunlukla nakitte | Ortalama maruziyet %34 → yükselişin çoğu kaçıyor (maliyetsiz bile +22.7%) |
| Maliyet + ücret | 413 işlem; işlem başı brüt +0.71% < maliyet ~0.80% → ~31 puan erime |
| Seçim edge'i yok | BULL rejimindeki 392 işlem brüt −0.08%, aynı pencerede IWM 0.00 |
| Rejim freni IWM'i zamanlamıyor | CAUTION/BEAR günlerinde (%40) IWM bileşik +27% (2021–23'te de BEAR günleri +11%) |
| Kuyruk bağımlılığı | En iyi %5 işlem çıkarılınca brüt ort. −1.48% (2021–23'te −1.11%) |

Sinyal kuralları 2024–26'ya göre değiştirilmedi (eğri uydurma olurdu). Yapısal tek aday: boş nakdin
maruziyeti.

| | Taban | **N1 boş nakit IWM'de** | N2 IWM, BEAR'de nakit | IWM al-tut |
|---|---:|---:|---:|---:|
| 50 bps — 6 yıl | +35.7% | **+68.9%** | +49.4% | +49.1% |
| 2021–23 | +42.6% | +35.7% | +28.8% | +4.5% |
| 2024–26 | −8.5% | +20.4% | +12.8% | +42.8% |
| Max düşüş | −31.8% | **−36.6%** | −32.9% | −31.9% |
| 20 bps (canlı) — 6 yıl | +63.2% | +102.6% | +79.5% | +49.1% |
| 2021–23 / 2024–26 | +52.8 / +3.5 | +46.0 / +33.7 | +38.6 / +25.2 | +4.5 / +42.8 |
| Max düşüş | −28.1% | −33.6% | −29.9% | −31.9% |

N1: ~190 IWM emri / 6 yıl (ayda ~2–3), ort. %55 IWM + %26 hisse. "Çekirdeksiz" mod tabanı birebir verdi.

**Karar (ön kayıtlı):** N1 ❌ — (a) +33 puan ✅, (b) 2021–23 yarısı −6.9 puan ❌ (tolerans 3), (c) max düşüş
−36.6% ❌ (sınır −35%). N2 ❌ — (b) −13.8 puan. **Canlı ürün değişmedi.**

**Dürüst sonuç:** 2024–26 açığının kök nedeni hisse işlemlerinin o dönemde maliyet sonrası endeksi
yenememesi + paranın üçte ikisinin nakitte durması. IWM çekirdeği açığın ~üçte ikisini kapatıyor ama
bedeli kötü yıllarda daha derin düşüş (2022'de IWM'le birlikte düşüyor) — ön kayıtlı şartlar bunu kabul
etmedi. Kullanıcı yönü: kazanç swing işlemlerinden gelecek (faiz yok, endeks çekirdeği değil) → boş nakit
ve maliyet erimesi swing tarafında çözülmeli. Hisse seçiminin edge'i ileri testte (Mayıs 2027) anlaşılır.

## Ek O — Swing tarafı: kazananı koştur, büyük pozisyon, CAUTION sınırı

Ön kayıt: `lab/PREREGISTRATION.md` Ek O (SHA256 `00778d9e…`), betik `lab/swing_o.py`, çıktı
`output/lab/o_swing.json`. Taban = canlı H6S + fren, Ek M portföyü (parite: 35.7% = 35.7%), 10.000$.
İkinci sinyal ailesi ölçülmedi: H1–H5'in hepsi 50 bps sonrası negatif.

| 50 bps + 1.5$ | 6 yıl | 2021–23 | 2024–26 | Max düşüş | İşlem | Net/işlem | Nakit | Karar |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Taban | +35.7% | +42.6% | −8.5% | −31.8% | 663 | +0.79% | %74 | — |
| O1 kazananı koştur (iz süren stop, ≤40 seans) | +43.2% | **+7.2%** | +28.4% | −29.1% | 500 | +1.40% | %65 | ❌ (b) 2021–23 −35 puan, (d) 20 bps'de +1.4 |
| O2 pozisyon %15 | **+66.2%** | +69.0% | −5.1% | **−37.9%** | 508 | +0.98% | %70 | ❌ (c) düşüş −35'i aşıyor |
| O3 CAUTION sınırı yok | −6.6% | +11.1% | −17.5% | **−52.5%** | 881 | +0.20% | %67 | ❌ hepsi |

20 bps + 1.5$ (canlı maliyet): taban +63.2% (DD −28.1), O1 +64.6% (−27.7), O2 +106.4% (−32.8), O3 +22.5% (−47.4).

**Okuma:**
- **O3:** CAUTION'da tek pozisyon sınırı ürünün en değerli kurallarından biri — kaldırınca toplam −42
  puan, düşüş −52%. Rejim freni işlemler için çalışıyor (IWM'i zamanlamasa da).
- **O1:** işlem başı net neredeyse ikiye katlanıyor (+0.79 → +1.40) ama para kazananlarda uzun kalınca
  kümelenen sinyallerin farklı bir alt kümesi alınıyor; sonuç dönemlere göre ters dönüyor (2021–23
  çöküyor, 2024–26 düzeliyor). Sağlam değil.
- **O2:** aynı edge'e daha büyük bahis — iki yarıda da daha çok para, düşüş de orantılı derin. Edge
  değil risk ayarı; ön kayıtlı düşüş sınırını geçemedi. Ayar zaten kullanıcıda (`h6s_position_pct`).

**Sonuç:** canlı ürün değişmedi. Swing kuralları bu sinyalle sınırına yakın; 2024–26 açığının çözümü
kural ayarı değil, sinyalin kendisi — o da ancak ileri testte (Mayıs 2027) ölçülür.

**Ek O kullanıcı kararı (2026-11-22):** O2 benimsendi — canlı H6S pozisyonu %15 (fren %7.5). Ön kayıtlı
düşüş şartını geçmediği bilinerek alındı (etiketli sapma). Beklenen (geçmiş test, 50 bps + 1.5$): +66%
/ max düşüş −38%; 20 bps'de +106% / −33%.

## Ek P — H9 "Büyük Koşu Avcısı" (35 gösterge, makine öğrenmesi, görülmemiş yıllarda sınav)

Ön kayıt Ek P (SHA `d797f073…`) ve P2 (`f0577b2b…`), betik `lab/h9_runner.py`, çıktılar
`output/lab/p_h9.json`, `p_h9b.json`. Eğitim 2021-01 → 2023-11, test 2024-01 → 2026-10 (karar yalnız test).
Arka plan (tüm dönem, betimleyici): evrende 20 seansta +%50 koşu 2.430 kez (yılda ~400) ama −%30 çöküş
2.4 kat daha sık; koşuların %27'si gece haber sıçraması; VCE koşuların yalnız %0.7'sini başında görüyor.

| Test (2024–26) | Taban | H9: koşu olasılığı | H9b: işlem parası |
|---|---:|---:|---:|
| Model isabeti | — | AUC 0.873 | sıra korelasyonu 0.046 |
| Seçilenlerde +%50 koşu | %1.5 | **%12.0** | %7.4 |
| Seçilenlerde −%30 çöküş | %3.0 | **%22.1** | %7.8 |
| İşlem (rejim çerçevesiyle) | — | 540 | 33 |
| Net / işlem (50 bps) | — | −3.58% | −3.58% |
| Portföy (%15, 50 bps + 1.5$) | IWM +46.7% / H6S −5.8% | **−79.7%** (DD −86%) | −10.8% (DD −39%) |
| Karar | | ❌ P2–P5 | ❌ P1–P5 |

**Okuma:** H9 büyük koşuları gerçekten önceden görüyor (8 kat) ama öğrendiği şey oynaklık; aynı hisseler
7 kat daha sık çöküyor → para kaybı. H9b'nin en güçlü göstergeleri VIX, piyasa genişliği, IWM getirisi —
yani "piyasa çöktükten sonra oynak küçük hisse al"; seçimlerin 112/257'si Nisan 2025 gümrük çöküşü
haftası, 157'si BEAR rejiminde (tek olay, doğrulanamaz; rejim freniyle de çelişiyor). Teknik göstergelerle
büyük koşu avı görülmemiş yıllarda para kazandırmadı. H9/H9b kapandı; canlı ürün değişmedi.

## Ek Q — H6SR "Kazananı koştur" gölge ileri testinde (canlıya dokunmadan)

Ön kayıt Ek Q (SHA `510649fa…`), kilit `PARAMS_H6SR` (`6d9c5a98…`). Ek O1'in kuralı (8. seans kapanışı
kârdaysa iz süren stop, en çok 40 seans) geçmiş testte işlem başı neti +0.79 → +1.40'a çıkardı ama
portföyde dönemden döneme ters döndü. Karar geleceğin verisine bırakıldı: gölge defterde H6S ile
**aynı sinyaller, aynı fren, aynı stop**, yalnız çıkış farklı. Gölge çıkışı lab kuralıyla 400 rastgele
yolda (eksik barlı) birebir. H4/H5/H6/H6S kilitleri değişmedi; canlı paper ürün değişmedi.
Kapı Ek C düzeni (≥6 ay ve ≥100 işlem, net CI > 0, IWM'i geçmek, düşüş > −35%) + aynı dönemde H6S'den
yüksek portföy → ancak o zaman kullanıcıya önerilir. Gölge sayfasında H6S'nin yanında görünür.

## Ek R — H6S'nin dokunulmamış yıllarda sınavı ve evren emülasyonundaki bölünme kusuru (24 Kasım 2026)

Ön kayıt: `lab/PREREGISTRATION.md` Ek R (bölümün LF satır sonlu SHA256'sı
`31fe5e5edea8b1135e97607a8ab7453b4a91e844c0cc56da42f2e7ff188632f4`; 2016–2020 verisi indirilmeden önce
yazıldı). Kod: [lab/oos_r.py](lab/oos_r.py). Veri kökü `output/lab_oos`: 3.599 hisse (2014-10 → 2021-03),
2.794 bölünme olayı, 2.217 hisse sayısı serisi, 839 bilanço takvimi (hepsi eksiksiz indi).

**Hüküm: KALDI.** Canlı ürünün kuralları (H6S), projede hiçbir kararda kullanılmamış 2016–2020 yıllarında
para kaybettirdi ve hisse seçiminde rastgele bir havuz hissesinden iyi değildi. Hazırlık sırasında bulunan
bir veri kusuru düzeltilince 2021–26 sonucu da eksiye döndü (R.3).

### R.1 Sınav sonucu (sinyal günleri 2016-01-04 → 2020-12-31, kurallar donuk)

| Ölçü | H6S | Kıyas |
|---|---:|---|
| İşlem | 971 (50 ay) | — |
| İşlem başı brüt | +0.24% | havuz +0.24%, IWM +0.25% |
| İşlem başı net (50 bps) | **−0.26%** | 20 bps'de +0.04% |
| Havuza göre fark | **−0.00** [−0.55, +0.58] | 2021–26 (kusurlu veri): +0.96 |
| Kazanma oranı / PF | %43.7 / 0.91 | medyan net −0.82% |
| En iyi %5 hariç net | −1.55% | — |
| **Portföy, canlı ayar** (%15, L2 freni, 50 bps + 1.5$, 10.000$) | **−56.0%** | **IWM al-tut +97.5%** |
| Max düşüş | −63.4% | — |
| Frensiz (R5) | −47.3% / düşüş −61.9% | — |

| Yıl | İşlem | Net/işlem | Havuz farkı | Portföy | IWM |
|---|---:|---:|---:|---:|---:|
| 2016 | 216 | −0.74 | +0.21 | −10.1% | +21.6% |
| 2017 | 198 | −0.41 | +0.08 | −12.2% | +14.6% |
| 2018 | 210 | −0.89 | −0.60 | −27.0% | −11.1% |
| 2019 | 139 | −1.61 | −1.09 | −18.9% | +25.4% |
| 2020 | 208 | +1.91 | +1.04 | −6.6% | +20.0% |

- **Ölçütler:** R0 yeterlilik ✔ · R1 net > 0 ve havuz farkı > 0 ✘ · R2 CI alt sınırı > 0 ✘ · R3 portföy >
  IWM ✘ · R4 düşüş > −35% ✘ · R5 frenin değeri ✘. §1 P1 ✔, P2–P6 ✘.
- **Fren ne yaptı:** üç düşüş penceresinde hesabı korudu (2016 başı 0.0% vs IWM −15.8%; 2018 son çeyrek −8.8%
  vs −26.8%; 2020 Şubat–Mart −5.0% vs −40.6%). Ama para yükseliş günlerinde kaybedildi: BULL rejiminde 948
  işlem, brüt +0.27% (maliyetin altında). Frensiz varyant daha az kaybettiği için R5 sağlanmadı.
- **Duyarlılık (hüküm değiştirmez):** %10 pozisyon −50.2% (düşüş −56.1); 20 bps −44.6%; 25.000$ hesap −49.1%;
  bilanço veri kalitesi kuralı olmadan n=1.006, −57.9%; H6SR çıkışı (Ek O1) −26.8% (düşüş −42.2).
- **Veri kalitesi:** işlem yapılan 578 hissenin hepsinde tarihli hisse sayısı serisi var (84 işlemde ilk gözlem
  sinyalden sonra → geriye taşındı); 100 işlem bölünme düzeltmesi gerektiren hissede; bilanço takvimi kuralı
  2.407 VCE isabetinin 80'ini "bilinmiyor" diye reddetti. İşlem getirileri [−35.8%, +151.8%] aralığında; stop
  234 işlem (ort. −8.0%), süre 737 işlem (ort. +2.9%) — veri hatası izi yok.
- **Yanlılık yönü:** evren 2026'da hâlâ listede olan hisseler (survivorship) → gerçek sonuç daha kötü olur.

### R.2 Bölünme kusuru (2016–2020 verisi görülmeden bulundu, ön kayıtta ilan edildi)

Yahoo fiyat ve hacmi bugüne kadarki bölünmelere göre düzeltilmiş verir; hisse sayısı serisi ise o günün ham
sayısıdır. Lab ikisini çarpıp piyasa değeri hesaplıyor, fiyat bandını da düzeltilmiş fiyatla uyguluyordu.
Sonuç: sonradan **birleşen** (ters bölünen) hisselerde 7 $ altı kâğıtlar 7 $ üstü görünüyor; sonradan
**bölünen** hisselerde büyük şirketler küçük şirket gibi görünüyor ya da fiyat tavanının üstündeki hisseler
banda giriyor. 2016'nın sıradan bir gününde verisi olan hisselerin %40'ında düzeltme katsayısı 1'den farklı.

Düzeltme (`lab/common.split_factor`, `actual_close`, `asof_window`, `shares_panel`): F(t) = t'den sonraki
bölünme oranlarının çarpımı; o günün gerçek fiyatı = düzeltilmiş × F, gerçek hacmi = düzeltilmiş ÷ F, piyasa
değeri = gerçek fiyat × o günün hisse sayısı. Evren üyeliği, havuz, sert filtreler ve motorun gördüğü 6 aylık
pencere gerçek değerlerle; getiriler düzeltilmiş fiyatla. Doğrulama: AMC 2021-01-19 → 3.06 $, MSTR 2021-01-04
→ 425 $, ANET 2021-06-03 → 344 $ / 26 milyar $ (gerçek değerlerle aynı). Bölünme dosyası olmayan kökte
(`output/lab`) davranış bit düzeyinde aynı: 2.529 aday, 1.145 işlem, +66.2% yeniden üretildi.

### R.3 Aynı kusurun 2021–26 sonucuna etkisi (etiketli: in-sample'a yeniden bakış, karar değil)

| 2021–26, aynı tanım (bilanço kuralı yok), 50 bps + 1.5$ | Eski (kusurlu evren) | Düzeltilmiş evren |
|---|---:|---:|
| İşlem | 1.145 | 1.134 (1.095 ortak, 50 çıktı, 39 girdi) |
| İşlem başı net (50 bps) | +0.64% | +0.23% |
| Havuza göre fark | +0.96 [+0.02, +1.97] | +0.60 [−0.28, +1.66] |
| Portföy %15 (canlı ayar) | **+66.2%** / düşüş −37.9 | **−30.2%** / düşüş −40.8 |
| Portföy %10 | +35.7% / −31.8 | −12.6% / −30.9 |
| Portföy %15, 20 bps | +106.4% | −12.3% |
| IWM al-tut | +46.9% | +46.9% |

- **Çıkan 50 işlemin ortalaması +9.3%** (toplam +464 puan); giren 39 işlemin ortalaması −0.2%.
- Eski koşudaki 1.145 işlemin **34'ü canlı evren kurallarına göre imkânsızdı** (gerçek fiyat < 7 $ veya > 250 $,
  ya da piyasa değeri 300 milyon–10 milyar $ dışında): ortalama getirileri +12.3%, kalanların +0.8%.
- Eski +66.2% = +6.624 $ kâr. Bunun **+5.055 $'ı tek işlem: AMC, 2021-01-19, +303%.** O gün AMC gerçekte
  3.06 $'dı (ürün 7 $ altını almaz); Ağustos 2023'teki 10→1 birleşme yüzünden veride 30.6 $ görünüyordu.
  Alınan 18 imkânsız işlemin toplam katkısı +4.494 $. Yalnız bu 34 işlem çıkarılınca (başka hiçbir şey
  değişmeden) sonuç +1.6%; evren tamamen düzeltilince −30.2%.
- Kalan kâr da tek bir uç olaya bağlı: GME 2024-05-02 (+292%, +7.507 $; gerçek ve alınabilir bir işlem) tek
  başına toplam kârdan büyük. P4 ("en iyi %5 çıkınca net > 0") bu kırılganlığı zaten işaretlemişti.
- Düzeltilmiş 2021–26 yıllık portföy (%15): 2021 −21.8, 2022 −4.8, 2023 +1.2, 2024 +28.4, 2025 −16.4,
  2026 −13.7. Bilanço veri kalitesi kuralıyla aynı koşu: n=1.070, −7.1% (düşüş −37.6) — yüzlerce işlemden
  hangilerinin nakde sığdığına bağlı, yani portföy sonucu yol bağımlı ve kırılgan.
- Düzeltilmiş 2021–26'da fren işe yarıyor (frensiz −66.3%); H6SR %15'te −22.9%, %10'da +15.9%.

### R.4 Kontroller

| Kontrol | Sonuç |
|---|---|
| Kod değişikliği eski sonucu bozdu mu? | Hayır: `output/lab` kökünde 2.529 aday ve 1.145 işlem birebir, +66.2% |
| Sınav betiği doğru hesaplıyor mu? | 2021–26 verisinde uçtan uca deneme: bilinen rakamları üretti |
| Kötü sonuç bölünme düzeltmesinden mi? | Hayır: düzeltmesiz 2016–2020 de KALDI (n=1.038, net −0.04%, portföy −36.9%, IWM +97.5%) |
| Bilanço kuralından mı? | Hayır: kuralsız −57.9% |
| Veri/simülasyon hatası? | İşlem dağılımı, en iyi/en kötü işlemler ve çıkış nedenleri incelendi; anormallik yok |

### R.5 Sonuç ve kararlar

1. **H6S'nin para kazandırdığına dair kanıt kalmadı.** Doğru veriyle iki dönemde de zarar: 2016–2020 −56%,
   2021–26 −30% (canlı ayar); IWM +98% ve +47%. İşlem başı net, iki dönem birlikte ≈ 0.
2. Ön kayıt gereği canlı paper ürünün kuralları ve gölge kilitleri değişmedi; nihai hakem gölge ileri test
   (canlı veride bölünme kusuru yok: Finviz o günün gerçek fiyatını verir). Ürün ekranlarındaki "Midas adayı"
   ifadesi ve geçersiz geçmiş test rakamları kaldırıldı; Emirler sayfasına sonuç notu eklendi.
3. Ek A–Q düzeltilmemiş evrenle üretildi ve yeniden hesaplanmadı. Oradaki olumlu bulgular (H6S, L2 freni,
   %15 pozisyon, 20 bps senaryosu) kanıt sayılmamalı. `output/lab` tarihsel kayıt olarak aynen duruyor;
   düzeltilmiş 2021–26 kökü `output/lab_is_split`.
4. **Bundan sonra kural:** yeni bir fikir gölgeye girmeden önce düzeltilmiş evrende **iki dönemde de**
   (2016–2020 ve 2021–2026) ön kayıtlı olarak sınanır. 2016–2020 dönemi H6S için kullanıldı: bu veride H6S
   kural/parametre/varyant denemesi yapılmaz.

Tekrar üretim:

```text
python lab/oos_r.py ohlcv      # fiyat + bölünme olayları → output/lab_oos
python lab/oos_r.py tickers && python lab/oos_r.py shares
LAB_WORKERS=4 python lab/oos_r.py h0
python lab/oos_r.py vce && python lab/oos_r.py earnings
python lab/oos_r.py run        # → output/lab_oos/r_oos.json
python -m pytest swing_trader/tests/test_lab_oos_rules.py
```

## Ek S — H4 ve H5'in iki dönemde sınavı (24 Kasım 2026)

Ön kayıt: `lab/PREREGISTRATION.md` Ek S (bölümün LF satır sonlu SHA256'sı
`14b3007e1ce759fd056fbe6510fdc02c52fc1520bc7dee8834f0c6eddbe1aeb2`; H4/H5'in 2016–2020 verisi indirilmeden ve
düzeltilmiş evrendeki hiçbir sonuçları görülmeden yazıldı). Kod: [lab/oos_s.py](lab/oos_s.py); kurallar Ek A
ile birebir (`lab/info_signals.py`, kilit `PARAMS_SHA256` 178c293e…). Veri: SEC DERA 2015Q3–2020Q4 (22 dosya)
ve 1.710 havuz hissesinin bilanço kayıtları (7'si boş: kapalı uçlu fonlar vb.); 2021–26 için Ek A'nın verisi,
bölünme düzeltmeli evrenle (`output/lab_is_split`).

**Hüküm: ikisi de KALDI.** Hiçbiri havuzu istatistiksel olarak yenemiyor, hiçbiri endeksi geçemiyor.

| 50 bps, %10/işlem portföy | H4 2016–2020 | H4 2021–26 | H5 2016–2020 | H5 2021–26 |
|---|---:|---:|---:|---:|
| İşlem (ay) | 727 (59) | 929 (64) | 3.728 (60) | 6.575 (71) |
| İşlem başı net | +1.29% | +0.33% | +1.00% | −0.35% |
| Havuzun aynı pencerede getirisi | +1.67% | +0.54% | +2.25% | −0.08% |
| **Havuza göre fark** | +0.12 [−0.73, +0.98] | +0.30 [−0.40, +1.02] | **−0.75 [−1.11, −0.38]** | +0.23 [−0.06, +0.53] |
| Havuz farkı pozitif yıl | 3/5 | 5/6 | 2/5 | 4/6 |
| En iyi %5 hariç net | −0.80% | −1.47% | −0.65% | −2.05% |
| **Portföy** | **+15.8%** | **−11.8%** | **−17.9%** | **−26.9%** |
| Max düşüş | −43.3% | −44.6% | −60.9% | −51.7% |
| **IWM al-tut** | **+102.0%** | **+47.8%** | **+103.8%** | **+40.1%** |
| S1 yeterlilik / S2 net / S3 fark CI / S4 > IWM / S5 düşüş | ✔ ✔ ✘ ✘ ✘ | ✔ ✔ ✘ ✘ ✘ | ✔ ✔ ✘ ✘ ✘ | ✔ ✘ ✘ ✘ ✘ |

| İki dönem birlikte | İşlem | Havuza göre fark (95% CI) | Net (50 bps) | Hüküm |
|---|---:|---|---:|---|
| H4 içeriden alım kümesi | 1.656 | +0.22 [−0.32, +0.75] | +0.75% | **KALDI** |
| H5 bilanço sürprizi | 10.303 | −0.12 [−0.36, +0.11] | +0.14% | **KALDI** |

- **H4:** işlem başı net iki dönemde de pozitif, ama bu avantaj değil piyasa getirisi: aynı pencerelerde rastgele
  bir havuz hissesi neredeyse aynısını kazandı (fark +0.22, CI sıfırı içeriyor). Portföyde 2016–2020 +15.8%
  (IWM +102%), 2021–26 −11.8% (IWM +48%); iki dönemde de düşüş −43/−45%.
- **H5:** 2021–26'daki küçük pozitif fark (+0.23) 2016–2020'de **anlamlı biçimde negatife** döndü (−0.75): pozitif
  sürprizle yükselen hisseler sonraki 20 seansta havuzun gerisinde kaldı. Açıklama saat damgaları iki dönemde de
  düzgün (%2–3'ü beklenen aralık dışında) → "zamanlama belirsiz" etiketi yok.
- 2016–2020'deki yüksek mutlak getiriler (havuz +1.7–2.3% / 20 seans) dönemin yükselişi ve survivorship'tir;
  bu yüzden ölçüt havuz farkı ve endeks kıyasıdır.
- **Karar (ön kayıt):** H4 ve H5 aday sayılmaz; gölge kayıtları kendi kapılarına (Ek C) kadar sürer. Parametre
  değişmedi, varyant denenmedi.

**Lab v3'ün genel sonucu (Ek R + Ek S, düzeltilmiş evren, iki dönem).** Canlı ürün (H6S), çıkış varyantı (H6SR) ve
gölgedeki iki bilgi sinyali (H4, H5): hiçbiri iki dönemin hiçbirinde IWM al-tut'u geçmedi; H4'ün 2016–2020
sonucu dışında hepsi mutlak olarak da ekside. Günlük barlı, long-only, kamuya açık veriyle çalışan small/mid-cap
swing stratejilerinde maliyet sonrası kanıtlanabilir bir avantaj bulunamadı.

```text
python lab/oos_s.py sec && python lab/oos_s.py earnings      # 2016–2020 verisi → output/lab_oos
python lab/oos_s.py run                                      # 2016–2020
LAB_DATA=output/lab_is_split LAB_EVAL_START=2021-01-04 LAB_EVAL_END=2026-11-20 python lab/oos_s.py run
python lab/oos_s.py verdict                                  # → output/lab_oos/s_verdict.json
```

## Ek T — Farklı türden iki fikir, büyük ve likit hisselerde: MOM ve DIP (24 Kasım 2026)

Ön kayıt: `lab/PREREGISTRATION.md` Ek T (bölümün LF satır sonlu SHA256'sı
`281227721bb3d79be60c9bd335ae9784698d25a8081caa9f73860c80fc1a59a3`; iki fikrin büyük hisse havuzundaki hiçbir
sonucu görülmeden ve veri indirilmeden yazıldı). Kod: [lab/liq_t.py](lab/liq_t.py), kurallar
[lab/rotation.py](lab/rotation.py) ve `lab/challengers.h2`. Veri: tek sürekli kök `output/lab_liq` — 3.609
hisse, 2014-10 → 2026-11-20, 1.785 bölünme olayı, 3.604 hisse sayısı serisi (eksiksiz). Havuz L (piyasa değeri
≥ 10 milyar $, bölünme düzeltmeli) medyan 460 hisse (2016–2020) ve 667 hisse (2021–26). Maliyet 10 bps
gidiş-dönüş + Midas 1.5$/emir; 10.000$; pozisyon başına %10.

**Hüküm: ikisi de KALDI.**

### MOM — lider rotasyonu (aylık, 12-1 momentum, en çok 10 hisse, yalnız BULL'da alım)

| | A: 2016–2020 | B: 2021–2026 |
|---|---:|---:|
| İşlem / ortalama tutuş | 116 / 93 seans | 142 / 84 seans |
| İşlem başı brüt (medyan) | +18.7% (−0.5%) | +5.0% (−9.0%) |
| Havuz L'ye göre fark | +14.0 [+1.6, +30.1] | +2.7 [−6.0, +12.7] |
| **Portföy** | **+300.9%** | **+22.0%** |
| **Max düşüş** | −32.4% | **−71.0%** |
| **SPY al-tut** (IWM) | +102.0% (+86.4%) | **+99.2%** (+40.1%) |
| T1 SPY'ı geçti / T2 düşüş > −35% | ✔ / ✔ | ✘ / ✘ |

| Yıl | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MOM portföyü | +16.5 | +48.5 | −1.0 | +8.8 | +115.1 | **−41.6** | **−24.2** | −1.5 | +86.8 | +44.5 | +3.7 |

- İki dönem birlikte: 258 işlem, havuz farkı +7.8 [+0.3, +16.8] → T3 ✔. T1 ve T2 dönem B'de sağlanmadı → **KALDI**.
- **Kazanç birkaç dev işlemde.** A'da en iyi 5 işlem (SE +743%, NVDA +458%, TSLA +311%, NIO +151%, XYZ +135%)
  toplam getirinin %83'ü; B'de en iyi 5 işlem (CVNA +372%, APP +244%, NVDA +170%, RKLB +167%, APP +146%)
  toplamın %154'ü — geri kalanların toplamı negatif. Medyan işlem iki dönemde de zararda.
- **2021–22 çöküşü.** Ocak 2021'de alınanlar 2020'nin uçan hisseleriydi (TSLA, NIO, ZM, MRNA, PLUG, ENPH, RUN,
  DKNG, NET, SE); 2021 sonunda portföyde AMC, GME, LCID, ASAN vardı. Hesap iki yılda yarıdan fazla eridi.
- Rejim kuralı (yalnız BULL'da alım) A'da getiriyi düşürdü (+301% vs kuralsız +409%), B'de artırdı (+22% vs
  +2.9%); düşüşü ikisinde de kurtarmadı (−38% ve −68% kuralsız).
- Duyarlılık: 20 bps +297.7% / +19.6%; 25.000$ +304.4% / +24.5%. Yılda ~36 emir → ücret önemsiz.
- Yanlılık: evrende sonradan listeden çıkan momentum hisseleri yok → gerçek sonuç daha kötü.
- **Etiketli gözlem (karar değil):** MOM bu projede havuzu istatistiksel olarak yenen ilk sinyal (birleşik CI alt
  sınırı +0.3). Ama ~17. hipotez (çoklu test), survivorship lehine çalışıyor ve fark birkaç uç işleme dayanıyor
  → kanıt sayılmaz. Risk profili (−71%) tek başına elenme nedenidir.

### DIP — panik dipleri (H2 kuralı: Close > SMA200, RSI(2) < 5; SMA5 üstü kapanışta ya da 10. seansta çıkış)

| | A: 2016–2020 | B: 2021–2026 |
|---|---:|---:|
| İşlem / kazanma oranı | 7.036 / %64 | 12.198 / %63 |
| İşlem başı brüt | +0.15% | +0.18% |
| Havuz L'ye göre fark | +0.03 [−0.04, +0.10] | +0.02 [−0.09, +0.12] |
| **Portföy (10.000$)** | **−59.7%** | **−100% (hesap tükendi)** |
| Yıllık emir | ~860 | ~910 |
| 50.000$ hesapla | +2.7% | −44.5% |

- Sinyalin kendine ait avantajı yok: aynı günlerde rastgele bir büyük hisse de aynı kadar toparlanıyor (fark ≈ 0).
- Sabit emir ücreti öldürüyor: 1.000$'lık pozisyonda gidiş-dönüş 3$ = %0.30, brüt kazanç %0.15–0.18. Yılda ~900
  emir ≈ 1.300$ ücret (10.000$'lık hesabın %13'ü).
- Betimleyici: iki fikir yarı yarıya iki alt hesapta: A +81% (düşüş −41%), B −50% (düşüş −80%).

### Lab v3'ün kapanış sonucu (Ek R + S + T)

Düzeltilmiş veride, iki ayrı dönemde, önceden yazılmış ölçütlerle sınanan altı strateji (H6S, H6SR, H4, H5, MOM,
DIP) ve önceki eklerdeki fikirlerle birlikte ~17 hipotezin **hiçbiri** iki dönemde de endeksi geçemedi. Tek
istikrarlı kazanç kaynağı piyasanın kendisi oldu (SPY +102% / +99%; IWM +98% / +47%). Ön kayıtta ilan edildiği
gibi geçmiş veri üzerindeki strateji arayışı kapatıldı; canlı paper ürün ve gölge ileri testleri aynen sürüyor.

```text
LAB_DATA=output/lab_liq LAB_OHLCV_START=2014-10-01 LAB_OHLCV_END=2026-11-21 LAB_SPLITS_END=2026-11-26 \
    LAB_TICKERS=output/lab_liq/tickers.txt python lab/fetch_ohlcv.py
python lab/liq_t.py shares && python lab/liq_t.py run        # → output/lab_liq/t_result.json
python -m pytest swing_trader/tests/test_lab_rotation.py
```

## Ek U — MOM "lider rotasyonu" gölge ileri testinde (25 Kasım 2026, kullanıcı kararı)

Ön kayıt: `lab/PREREGISTRATION.md` Ek U (bölümün LF satır sonlu SHA256'sı
`ab00c3248f054df0849b3460119ae5c37379cf6704896c2ba53a8785e62fe5b2`), kilit `PARAMS_MOM` (`ac313589…`).
MOM geçmiş sınavda KALDI ve Ek T'ye göre kapanması gerekiyordu; kullanıcı kararıyla **yalnız gölge ileri teste**
alındı (etiketli istisna). Gerçek para yok, canlı paper ürün değişmedi, geçmiş sınavın hükmü değişmedi; MOM
gerçek para adayı değildir.

- **Kural:** Ek T MOM ile birebir. `swing_trader/shadow/rules.mom_facts` + `mom_decide`, lab kuralıyla
  (`lab/rotation.mom_trades`) sentetik veride aynı işlemleri üretiyor (üç satış nedeni — sıra, trend, havuz —
  dahil; `swing_trader/tests/test_shadow_mom.py`).
- **Canlı akış:** gölge koşusu her sabah çalışır; karar yalnız ayın son seansı için verilir (ertesi sabah,
  açılıştan önce). Evren Finviz'den (piyasa değeri > 10 milyar $; 2026-11'de 863 hisse, ~80 sn), fiyatlar canlı
  fetcher'dan. Satılacak hisse işaretlenir ve ertesi açılıştan kapatılır; alınacaklar ertesi açılıştan girer.
- **Güvenlik payları:** evren 400 hisseden azsa ya da hisselerin %80'inde karar günü barı yoksa karar verilmez
  (`deferred`) ve yedek tetikleyiciler yeniden dener — eksik evrenle karar, eldeki hisseleri yanlışlıkla
  sattırırdı. Kaçırılan ay sonu sonraki koşuda geç işlenir ve "geç karar" işaretlenir (değerlendirme dışı).
- **Kapı:** ≥ 24 ay ve ≥ 40 kapanmış işlem; net ortalama (10 bps) > 0 ve CI alt sınırı > 0; portföy (10 bps +
  1.5$/emir) > SPY al-tut; max düşüş > −35%. 36. ayda hâlâ aday değilse KALDI. Rapor ve sayfa MOM için SPY'ı
  kıyas alır; diğer stratejilerin maliyeti, kıyası (IWM) ve kapıları değişmedi.
- **İlk karar:** 2026-11-30 (Kasım'ın son seansı) → 2026-12-01 açılışı. En erken değerlendirme ~Kasım 2028.

## Ek V — PRO: kazanan swing trader'ların yayımlanmış yöntemi, tek paket (26 Kasım 2026, kullanıcı kararı)

Ön kayıt: `lab/PREREGISTRATION.md` Ek V (bölümün LF satır sonlu SHA256'sı
`c482e3da361748a2272bb3e37c47b1f1e45e7e2312ba851386ae6871a17c7a2a`; kural setinin hiçbir sonucu görülmeden ve
bilanço verisi indirilmeden yazıldı). Ek T'de kapatılan geçmiş veri arayışının kullanıcı kararıyla açılmış etiketli
istisnasıdır (~18. hipotez). Kod: [lab/pro_v.py](lab/pro_v.py), kurallar [lab/pro_rules.py](lab/pro_rules.py),
testler `swing_trader/tests/test_lab_pro.py` (19 test; vektörel VCE tetiği üretimdeki `check_vce_breakout` ile
3.000+ pencerede birebir). Fiyat verisi Ek T'nin kökü (`output/lab_liq`); büyüme verisi SEC `companyfacts.zip`
(2.827 hissede çeyreklik satış + net kâr; NVDA, AAPL, TSLA rakamları şirket açıklamalarıyla doğrulandı).

**Paket.** Havuz G (fiyat ≥ 10 $, piyasa değeri ≥ 1 mlr $, dolar hacim > 10M $; medyan 1.065 / 1.415 hisse) ∧
büyüme (son çeyrek satışı yıllık ≥ %25 artmış, net kâr artmış; ilk dosyalanan değer, dosya tarihinden sonra) ∧
lider (Minervini trend şablonu + 12 aylık getiri havuzun en iyi %20'si) ∧ ürünün VCE kırılımı ∧ piyasa BULL.
Giriş ertesi açılış; stop = sinyal günü dibi, en çok %8; çıkış = kapanış SMA50 altına inince ertesi açılış (süre
sınırı yok); boyut = %1 risk, en çok %25, iki zarardan sonra %0.5. Maliyet 20 bps + Midas 1.5$/emir; 10.000$.

**Hüküm: KALDI** (iki dönemde de SPY'ın gerisinde).

| | A: 2016–2020 | B: 2021–2026 |
|---|---:|---:|
| Sinyal düzeyi işlem / portföyün aldığı | 104 / 87 | 161 / 152 |
| Kazanma oranı | %25.0 | %16.1 |
| Ortalama kazanç / ortalama kayıp | +15.2% / −4.2% | +40.3% / −5.3% |
| İşlem başı brüt (medyan net) | +0.68% (−3.0%) | +2.05% (−4.5%) |
| Havuz G'ye göre fark | +0.83 [−1.05, +2.91] | +2.32 [−1.21, +6.99] |
| **Portföy** | **+6.4%** | **+52.2%** |
| **Max düşüş** | −14.7% | −26.2% |
| **SPY al-tut** (IWM) | **+102.0%** (+86.4%) | **+99.2%** (+40.1%) |
| Ortalama nakit oranı | %75 | %74 |
| V1 SPY'ı geçti / V2 düşüş > −35% | ✘ / ✔ | ✘ / ✔ |

| Yıl | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PRO portföyü | −2.9 | +0.2 | −2.0 | +14.0 | −2.2 | −3.0 | −3.9 | +4.6 | −5.0 | +20.6 | +36.0 |

- İki dönem birlikte: 265 işlem, havuz farkı +1.74 [−0.69, +4.62] → V3 ✘. V0 ✔ (≥ 60 işlem), V2 ✔, V1 ✘ → **KALDI**.
- **Ne oldu:** yöntem tarif edildiği gibi davrandı — çok sayıda küçük zarar (stop çıkışları ortalama −4.3% / −5.4%),
  az sayıda büyük kazanç (iz süren çıkışlar ortalama +11% / +32%, ~50 seans). Hesap iki dönemde de artıda kaldı ve
  düşüş sınırı aşılmadı (projede kırılım ailesinde ilk). Ama kazanç endeksin çok altında: paranın dörtte üçü nakitte
  bekledi ve kâr birkaç işleme bağlı — en iyi 3 işlem çıkarılınca ortalama işlem iki dönemde de zararda (−0.64% /
  −1.43%); B'nin kazancı 2025–26'daki üç işlemden (MXL +219%, WDC +200%, MU +137%), A'nınki 2019'dan.
- Duyarlılık (hüküm değiştirmez): 10 bps +7.9% / +55.4%; 50 bps −3.7% / +42.9%; 25.000$ +8.0% / +56.1%.
- Büyüme verisi kapsamı: lider + kırılım + BULL sinyallerinin %77'sinde (489/633) ve %75'inde (709/947) veri vardı;
  şartı %21 / %22'si sağladı. Verisi olmayanlar (çoğu çeyreklik XBRL dosyalamayan yabancı şirket) reddedildi.

**Betimleyici kıyaslar (hüküm değil; ön kayıtta "hangi parça ne katıyor" için ilan edildi, sonradan seçilemez).**

| Paketten çıkarılan / değiştirilen | A portföy (düşüş) | B portföy (düşüş) | Havuz farkı A / B |
|---|---:|---:|---:|
| — (PRO) | +6.4% (−14.7) | +52.2% (−26.2) | +0.83 / +2.32 |
| Büyüme şartı yok | +13.0% (−38.4) | **−58.9%** (−67.7) | −0.03 / −0.10 |
| Lider şartı yok | +36.4% (−21.4) | +64.0% (−22.8) | +2.84 [+0.31, +6.07] / +2.38 [+0.50, +4.47] |
| Piyasa şartı yok | +11.3% (−15.2) | +48.4% (−32.9) | +0.33 / +2.87 |
| Çıkış 8. seans kapanışı | +9.4% (−6.6) | −9.6% (−17.8) | +1.19 / +0.70 |
| Sabit %10 boyut | +0.6% (−12.1) | +19.8% (−26.1) | aynı işlemler |

- **Büyüme şartı** seçimi sıfırdan artıya çeviren tek parça: şart olmadan aynı kırılımların havuza göre farkı ≈ 0
  ve hesap B'de −59%. (Projede fiyat dışı bilginin kırılım sinyaline değer kattığı ilk gözlem.)
- **Lider şartı** (trend şablonu + göreli güç) bu veride değer katmadı; onsuz sonuç daha iyi ve havuz farkı iki
  dönemde ayrı ayrı sıfırın üstünde. Bu, beş betimleyici kıyastan biri olarak sonradan görülen bir sonuçtur
  (çoklu karşılaştırma); yine de iki dönemde SPY'ın gerisinde (+36% vs +102%, +64% vs +99%). Kanıt sayılmaz.
- **Kazananı tutma** B'de belirleyici (8 seansta satınca −9.6%); **değişken boyut** iki dönemde de katkı sağladı.
- Yanlılık: survivorship lehte (evren 2026'da listede olanlar); gün içi giriş sınanamadı.

**Sonuç.** Kazanan swing trader'ların yayımlanmış yöntemi, mekanik uygulandığında hesabı korudu ve az da olsa
büyüttü, ama endeksi iki dönemde de geçemedi. Ön kayıt gereği kapandı. Ek T'nin kapanış sonucu değişmedi: ~18
hipotezin hiçbiri iki dönemde de endeksi geçmedi.

```text
python lab/pro_v.py facts     # companyfacts.zip → output/lab_liq/sec_facts/quarters.parquet (tek süreç; bellek)
python lab/pro_v.py run       # → output/lab_liq/v_result.json, v_trades_PRO_{A,B}.parquet
python -m pytest swing_trader/tests/test_lab_pro.py
```

## Ek W — GRW "büyüme + kırılım" gölge ileri testinde (26 Kasım 2026, kullanıcı kararı)

Ön kayıt: `lab/PREREGISTRATION.md` Ek W (bölüm SHA256, LF:
`bed4ddd646a464d03db16a62c1ccee68be5e61623c57a370c34e6929142e5de6`; ileri testin hiçbir verisi yokken yazıldı).
Ek V'deki "KALDI → kapanır" sonucunun etiketli istisnasıdır: Ek V'nin ön kayıtlı paketi kaldı; "lider şartsız"
kıyası sonuç görüldükten sonra seçildi ve endeksi iki dönemde de geçemedi. **Kanıt değildir; gerçek para adayı
değildir.** Yalnız ileriye doğru izlenir; canlı paper ürün ve diğer gölge kilitleri değişmedi.

- **Kural (donuk, `PARAMS_GRW` kilidi `ca1d88da…c7198`):** havuz G (fiyat ≥ 10 $, piyasa değeri ≥ 1 mlr $, dolar
  hacim > 10M $) ∧ VCE kırılımı ∧ büyüme (son çeyrek satışı yıllık ≥ %25, net kâr artmış; SEC, dosya tarihi <
  sinyal günü) ∧ SPY rejimi BULL. Giriş ertesi açılış; stop = sinyal günü dibi, en çok %8; çıkış = Close < SMA50 →
  ertesi açılış; süre sınırı yok. Boyut %1 risk ÷ stop uzaklığı, en çok %25, iki zarardan sonra %0.5.
  Değerlendirme: 20 bps + 1.5$/emir, kıyas SPY.
- **Kod:** `swing_trader/shadow/growth.py` (SEC kayıtlarından çeyrek tablosu ve büyüme şartı; lab ile birebir),
  `rules.py` (`grw_pool`, `grw_plan`), `sources.py` (`grw_hits`: Finviz ön elemesi + canlı barlar + üretimin
  `check_vce_breakout` fonksiyonu; `sec_growth_facts`: SEC `companyconcept`), `runner.py` (`run_grw`; açık
  işlemler ortak `update_trades` içinde `grw_plan` ile), `report.py` (risk tabanlı boyut, kapı ≥ 24 ay ve ≥ 60
  işlem, 36. ayda karar).
- **Parite:** `swing_trader/tests/test_shadow_grw.py` (22 test) — büyüme tablosu ve günlük şart lab ile aynı
  (rastgele kayıt setleri), `grw_plan` lab işlemleriyle aynı giriş/stop/çıkış (STOP ve TRAIL), rapor portföyü
  lab'ın risk tabanlı portföyüyle aynı sonuç. Canlı SEC uç noktası ile lab'ın toplu dosyası NVDA, TSLA, CROX,
  ANET, MXL için aynı çeyrek tablosunu ve aynı günlük şartı verdi.
- **Canlı deneme (yerel defter, üretime dokunmadan):** 2026-11-25 için 138 aday, 137 güncel bar, VCE 0 → kayıt yok
  (27 sn). Zorlanmış adaylar ve BULL ile: NVDA alındı (satış +%106), CROX büyüme şartından elendi (+%4.6), ASML'de
  çeyreklik SEC verisi yok → ret. Gerçek SPY rejimi o gün BEAR olduğundan rejim düzelene kadar GRW alım yapmaz.
- **Canlı ile lab farkları:** aday listesi Finviz'den, piyasa değeri Finviz'den; portföy değerlemesi gölge raporu
  düzeninde (aynı günün çıkışları girişlerden önce nakde döner). Elenen kırılımlar nedenleriyle kaydedilir.

## Ek X — TRD: büyüyen şirket + yükselen eğilim, haftalık karar (2026-11-28) → KALDI

Kullanıcı ürünün tek grafik kalıbına (VCE) bağımlılığını sorun olarak gördü. Sınanan kural (ön kayıt Ek X, sonuç
görülmeden yazıldı): havuz G ∧ büyüme (satış yıllık ≥ %25, net kâr artmış) ∧ Close > SMA50 > SMA200; haftada bir
karar, ertesi açılışta işlem; sıra 12 aylık getiri; sabit %8 stop; hafta kapanışı SMA50 altındaysa satış; %1 risk
(pozisyon %12.5, en çok 8 hisse); 20 bps + 1.5$/emir; yeni alım yalnız SPY rejimi BULL iken.

| | A 2016–2020 | B 2021–2026 |
|---|---|---|
| Portföy | +44.3% | **−68.2%** |
| Max düşüş | −25.7% | −76.8% |
| SPY al-tut | +102.0% | +99.2% |
| İşlem / kazanma | 314 / %33 | 578 / %18 |
| Stop ile çıkan | %46 | %71 |
| Havuz farkı [CI] | +1.18 [−0.68, +3.18] | −0.99 [−2.97, +1.21] |
| Boşta nakit | %31 | %37 |

Betimleyici: büyüme şartsız −20.6% / −81.8%; piyasa şartsız +48.7% / −62.6%; satış büyümesi sırası +44.7% / −53.7%.

**Sonuç.** Kırılım kalıbını kaldırmak paranın boşta kalmasını azalttı ama hesabı dönem B'de batırdı: en hızlı
yükselmiş hisseler seçilince %8 stop sürekli çalıştı. Bu, "büyüme + kırılım"da (Ek V kıyası, +36.4% / +64.0%)
kırılım şartının işe yaradığını gösterir: şart kaldırılınca seçim avantajı kayboldu. TRD kapandı, varyantı
denenmez. Önceden sabitlenen kural ve kullanıcı kararı gereği canlı sanal ana kural H6S'den GRW'ye geçti.

Kod: `lab/trd_rules.py` (saf kurallar), `lab/trend_x.py` (koşucu), test `swing_trader/tests/test_lab_trd.py` (10).
Yeniden üretim: `python lab/trend_x.py run` (veri Ek V ile aynı; indirme yok).

### Canlı sanal ana kural: H6S → GRW (2026-11-28)

Ek X'in önceden sabitlenen sonucu ve kullanıcı kararıyla canlı paper ürünün otomatik girişi GRW kuralına geçti
(`auto_scan.strategy = "GRW"`; saklı "H6S" ayarı GRW olarak okunur). H6S yeni pozisyon açmaz; açık H6S pozisyonları
kendi kuralıyla kapanır ve gölge ileri testi sürer. Eski kurallar kontrol grubu olarak devam eder.

| Parça | Yer |
|---|---|
| Giriş (kırılım + SPY BULL + SEC büyüme, risk tabanlı boyut) | `api/auto_scan._auto_track_grw` (gölgeyle aynı `grw_hits`, `growth_check`, `_regime_on`) |
| PENDING kaydı ve açılış onayı (stop = max(kırılım günü dibi, açılış − %8); açılış ≤ dip → ret) | `paper_trading/tracker._add_grw_trade`, `confirm_pending_trades` |
| Çıkış (stop; kapanış < SMA50 → ertesi açılış) | `paper_trading/execution.evaluate` (`trend_hold`) |
| Emir listesi | `api/routers/orders.build_orders` (GRW planı + `legacy_h6s`) |
| Ana sayfa alım durumu | `api/routers/regime.entry_status` |

Lab/gölge ile farklar: (1) adet sinyal günü kapanışıyla hesaplanır (emir açılıştan önce girilebilsin diye; lab
açılış fiyatıyla boyutlar); (2) pozisyon takibi temettü düzeltmesiz fiyatla yapılır (aylarca tutulan pozisyonda
düzeltilmiş fiyat her temettüde geçmiş barları değiştirir); (3) hesap = başlangıç + kapanmış GRW işlemlerinin net
sonucu (açık pozisyonların kârı sayılmaz). Parite: canlı çıkış motoru 60 rastgele fiyat yolunda gölge kuralı
(`rules.grw_plan`) ile aynı çıkış günü, nedeni ve fiyatını verir (`tests/test_trading_correctness.py`).

## Ek Y — GRW sinyallerine okuma notu (ileri test, 2026-11-28)

Ön kayıt `lab/PREREGISTRATION.md` Ek Y (SHA256 `738bcea1f0a6e6e7eb31e0e32f5471827fb3570ef0016ecd312ba328b0e219b8`),
okuma notu üretilmeden yazıldı. Gölge defterde PENDING yazılan her GRW kaydına, girişin açılışından önce dil modeli
bir şirket kartı (iş tanımı, sektör, SEC satış ve net kâr/zarar, fiyat, en çok 10 haber başlığı) okuyup AL ya da ATLA
yazar. GRW'nin girişi, çıkışı ve boyutu değişmez; not yalnız `details.reading`'e yazılır. Geçmiş veriyle sınanmaz
(model geçmişi biliyor olabilir). Değerlendirme: zamanında okunmuş ≥ 40 kapanmış işlem ve her grupta ≥ 10; Y1 AL
ortalaması > ATLA ortalaması, Y2 ATLA ortalaması < 0.

Kod: `swing_trader/shadow/reading.py` (sabit talimat, `READ_PROMPT_SHA256` testte sabitlenmiş), `runner.run_grw_reading`,
`sources.company_profile` / `read_signal`, rapor `report.reading`, Gölge sayfası "Okuma notu" kartı ve işlem satırı.
Model, sunucunun dil modeli istemcisi (`LLMClient`, sağlayıcı ve model kayda yazılır); anahtar yoksa not `NO_LLM`
olarak yazılır ve değerlendirmeye girmez. Okuma eksikliği koşu sağlığını bozmaz.

Yerel deneme (2026-11-28, gerçek SEC verisi, hüküm değil): LWLG (çeyrek satışı 37.500 $, zarar büyüyor) → ATLA
("satış tabanı anlamsız, nakit yakıyor"); WDC (satış 4.38 milyar $, +%55.5, kâr artıyor) → AL.

## Ek Z — bilanço öncesi alım yapmama kuralı: KALDI (2026-11-28)

Ön kayıt Ek Z (SHA256 `a81d3a09…cfb59f`), veri indirilmeden yazıldı. Kural: GRW sinyali, bilanço tepki seansı
pozisyonun 2.–10. seansına düşüyorsa alınmaz (SEC 8-K madde 2.02 zaman damgası, UTC → ET). Sonuç: A **+36.4 → +12.7%**,
B +64.0 → +64.8% (SPY +102 / +99); elenen 48 işlemin ort. net getirisi +4.91, kalanlarınki +1.55 — kural kazananları
eledi. Bilanço gününü taşıyan 93 işlemin yalnız 7'si boşlukla stopun altında açıldı. Takvim kapsaması %97–99.
Kod `lab/earnings_z.py`, saf kurallar `lab/ern_rules.py`, test `swing_trader/tests/test_lab_ern.py`. Canlı değişmez;
varyant denenmez.

## Ek AA — piyasa şartı olmadan GRW: KALDI (2026-12-02)
Koşu: `lab/any_aa.py run` (`output/lab_liq/aa_result.json`, `aa_run.log`); ön kayıt SHA256
`9739ffe0af717acab0af377dc82f4435e5bc2f356ef15ff6aacc389bc8314860` (commit 0a313ed, koşudan önce). GRW iki dönemde
kayıtlı rakamlarla birebir üretildi.

| Dönem | GRW (yalnız BULL) | ANY (şartsız) | SPY |
|---|---|---|---|
| A 2016–2020 | +36.4% (düşüş −21.4, 138 işlem) | +75.9% (düşüş −21.0, 178) | +102.0 |
| B 2021–2026 | +64.0% (düşüş −22.8, 267) | +87.5% (düşüş −29.4, 349) | +99.2 |

- AA1 (para, iki dönem) ✔ · **AA2 (düşüş ≤ 3 puan kötü) ✘ — B'de 6.6 puan kötü** · AA3 (BULL dışı işlemler ort. net
  > 0) ✔ (n=179, +6.39). **Hüküm: KALDI.**
- Betimleyici (hükmü değiştirmez): BULL dışı kârın tamamına yakını birkaç işlemden: A'da en iyi 5 hariç ort. net
  −0.56 (medyan −3.3), B'de en iyi 5 hariç +0.21 (medyan −3.9); B'nin tek işlemi WDC (2025-04-30, +482%) BULL dışı
  toplamın yarısı. 2022'de ANY −15.5 vs GRW −2.4. Yani "her koşulda al" fazladan parayı birkaç piyango kırılımından
  (2020 Nisan, 2025 Nisan dip dönüşleri) alıyor; tipik BULL dışı işlem zarar ediyor.

**Sonuç (önceden sabit kural uygulandı).** Canlı değişmez; GRW yalnız BULL'da alır. "Yalnız BEAR'de kapalı", VIX ya
da IWM rejimi gibi ara varyantlar bu veride denenmez.
