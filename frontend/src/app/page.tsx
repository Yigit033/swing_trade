"use client";
import { usePerformance, usePending, useRegime } from "@/hooks/useApi";
import type { GrwScan, JobState, PerformanceSummary, RegimeData, RuleCheck, SystemHealth, Trade } from "@/lib/api";
import { StrategyBadge } from "@/components/StrategyBadge";
import { TrendingUp, TrendingDown, Activity, Clock, Target } from "lucide-react";

function MetricCard({
  label, value, sub, positive, icon: Icon, color = "blue"
}: {
  label: string; value: string; sub?: string;
  positive?: boolean; icon?: React.ElementType; color?: string;
}) {
  const colors = { blue: "#3b82f6", green: "#22c55e", red: "#ef4444", purple: "#a855f7", yellow: "#f59e0b", teal: "#14b8a6" };
  const c = colors[color as keyof typeof colors] || colors.blue;
  return (
    <div className="metric-card">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start" }}>
        <div style={{ fontSize: "0.78rem", color: "var(--text-muted)", fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.05em" }}>
          {label}
        </div>
        {Icon && (
          <div style={{ width: 32, height: 32, borderRadius: 8, background: `${c}20`, display: "flex", alignItems: "center", justifyContent: "center" }}>
            <Icon size={15} color={c} />
          </div>
        )}
      </div>
      <div style={{ fontSize: "1.75rem", fontWeight: 800, marginTop: 10, letterSpacing: "-0.02em", color: positive === true ? "var(--green)" : positive === false ? "var(--red)" : "var(--text-primary)" }}>
        {value}
      </div>
      {sub && (
        <div style={{ fontSize: "0.75rem", color: "var(--text-secondary)", marginTop: 4 }}>
          {sub}
        </div>
      )}
    </div>
  );
}

/** Kapanış durumu → düz neden + rozet rengi. */
const CLOSE_REASON: Record<string, [string, string]> = {
  TARGET: ["hedefe ulaştı", "badge-green"],
  STOPPED: ["stop oldu", "badge-red"],
  TRAILED: ["satış şartı geldi", "badge-yellow"],
  TIMEOUT: ["süre doldu", "badge-blue"],
  MANUAL: ["elle kapatıldı", "badge-blue"],
  REJECTED: ["alınmadı", "badge-blue"],
};

function PnlCell({ pnl, pct }: { pnl?: number | null; pct?: number | null }) {
  if (pnl == null) return <span style={{ color: "var(--text-muted)" }}>—</span>;
  const pos = pnl >= 0;
  return (
    <div>
      <span style={{ color: pos ? "var(--green)" : "var(--red)", fontWeight: 600 }}>
        {pos ? "+$" : "-$"}{Math.abs(pnl).toFixed(2)}
      </span>
      {pct != null && (
        <div style={{ fontSize: "0.72rem", color: pos ? "var(--green)" : "var(--red)", opacity: 0.8 }}>
          {pos ? "+" : ""}{pct.toFixed(2)}%
        </div>
      )}
    </div>
  );
}

function fmtDate(d?: string | null) {
  if (!d) return "—";
  return d.slice(0, 10);
}

const OUTCOME: Record<string, { text: string; color: string }> = {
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

const WIDE_KIND: Record<string, string> = { SML: "küçük şirket kırılımı", THR: "hacimli sıçrama" };

/** Taramanın bittiği an, Türkiye saatiyle ("tarandı 5 Ara 01:47"). Kayıtta saat yoksa boş. */
function scanTime(iso?: string): string {
  const d = iso ? new Date(iso) : null;
  if (!d || Number.isNaN(d.getTime())) return "";
  return "tarandı " + d.toLocaleString("tr-TR", {
    timeZone: "Europe/Istanbul", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit",
  }) + " (TR)";
}
const WIDE_OUTCOME: Record<string, { text: string; color: string }> = {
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

/** Ana kural (GRW) ne buldu: piyasa şartına ne kadar uzağız + son seansların hunisi ve kırılım veren hisseler. */
const JOB_STATE: Record<JobState, [string, string]> = {
  OK: ["var(--green)", "çalıştı"],
  PARTIAL: ["var(--yellow)", "çalıştı, eksik var"],
  WAITING: ["var(--text-muted)", "henüz çalışmadı (bekleniyor)"],
  MISSED: ["var(--red)", "ÇALIŞMADI"],
};

/** Otomatik işler beklenen seans için çalıştı mı? Biri sessizce durursa burada kırmızı görünür. */
function SystemHealthCard({ h }: { h: SystemHealth }) {
  const deadline = scanTime(h.next_deadline).replace("tarandı ", "");
  const rows: [string, JobState, string | null | undefined, string | null | undefined, string, string][] = [
    ["Gece taraması (üç sanal hesap)", h.scan.state, h.scan.last_asof, h.scan.finished_at,
      h.scan.issue ? `eksik: ${h.scan.issue}` : "", "cron-job.org işini kontrol edin"],
    ["Gölge koşusu (10 kural, işlem açmaz)", h.shadow.state, h.shadow.last_asof, h.shadow.finished_at,
      [(h.shadow.overdue_sessions ?? 0) > 0 ? `${h.shadow.overdue_sessions} seans kayıp` : "",
        h.shadow.issues.length ? `eksik: ${h.shadow.issues.join(", ")}` : ""].filter(Boolean).join(" · "),
      "GitHub → Actions → Shadow Run'ı kontrol edin"],
  ];
  const bad = rows.some((r) => r[1] === "MISSED");
  return (
    <div className="glass-card" style={{ padding: "12px 22px", marginBottom: 20, borderLeft: `3px solid ${bad ? "var(--red)" : "var(--border)"}` }}>
      <div style={{ fontSize: "0.8rem", fontWeight: 700, marginBottom: 6 }}>
        Otomatik işler çalışıyor mu? <span style={{ fontWeight: 400, color: "var(--text-muted)" }}>
          Beklenen seans {h.expected_asof} · son an {deadline}</span>
      </div>
      {rows.map(([name, state, asof, at, note, fix]) => (
        <div key={name} style={{ fontSize: "0.78rem", lineHeight: 1.7, color: "var(--text-secondary)" }}>
          <span style={{ color: JOB_STATE[state][0], fontWeight: 700 }}>●</span> {name}:{" "}
          <b style={{ color: JOB_STATE[state][0] }}>{JOB_STATE[state][1]}</b>
          {" · son çalıştığı seans "}{asof ?? "—"}{at ? `, ${scanTime(at).replace("tarandı ", "")}` : ""}
          {note ? ` · ${note}` : ""}{state === "MISSED" ? ` — ${fix}.` : ""}
        </div>
      ))}
    </div>
  );
}

function GrwScanCard({ regime }: { regime: RegimeData }) {
  const scans = regime.entries?.scans ?? [];
  const bd = regime.bull_days_5;
  const ma50 = regime.ma50 ?? 0, ma200 = regime.ma200 ?? 0, spy = regime.spy_price ?? 0;
  const gap50 = ma50 > 0 && spy > 0 ? (spy / ma50 - 1) * 100 : null;
  const bull = regime.regime === "BULL";
  return (
    <div className="glass-card" style={{ padding: "16px 22px", marginBottom: 20 }}>
      <h2 style={{ margin: "0 0 10px", fontSize: "1rem", fontWeight: 700 }}>Ana kural ne buldu? (büyüme + kırılım)</h2>
      <div style={{ fontSize: "0.8rem", color: "var(--text-secondary)", lineHeight: 1.6, marginBottom: 12 }}>
        <b>Piyasa şartı:</b> alım için SPY&apos;ın son 5 kapanışının en az 4&apos;ü hem 50 günlük ({ma50 ? ma50.toFixed(0) : "—"})
        hem 200 günlük ({ma200 ? ma200.toFixed(0) : "—"}) ortalamanın üstünde olmalı.{" "}
        {bd != null && (
          <span style={{ color: bull ? "var(--green)" : "var(--yellow)", fontWeight: 600 }}>
            Şu an {bd}/5{bull ? " — şart sağlanıyor, alım açık." : "."}
          </span>
        )}
        {!bull && gap50 != null && (
          <> SPY {spy.toFixed(0)}: 50 günlük ortalamanın {gap50 < 0 ? `%${Math.abs(gap50).toFixed(1)} altında` : `%${gap50.toFixed(1)} üstünde`}.
            {" "}Birkaç günlük yükseliş (5 gün {regime.spy_5d_return != null ? `${regime.spy_5d_return >= 0 ? "+" : ""}${regime.spy_5d_return.toFixed(1)}%` : "—"}) tek başına yetmez; kural kalıcı bir yükseliş bekler.</>
        )}
      </div>
      {scans.length === 0 ? (
        <div style={{ fontSize: "0.8rem", color: "var(--text-muted)" }}>
          Tarama kaydı henüz yok — ilk kayıt bir sonraki gece taramasında oluşur.
        </div>
      ) : (
        <div style={{ overflowX: "auto" }}>
          <table className="data-table" style={{ fontSize: "0.78rem", width: "100%" }}>
            <thead>
              <tr><th>Seans (ABD kapanış günü) · tarama saati</th><th>Taranan</th><th>Kırılım</th><th>Hisseler</th><th>Ana kural dışı (sıçrama hesabı + izleme)</th></tr>
            </thead>
            <tbody>
              {scans.map((s: GrwScan) => (
                <tr key={s.asof}>
                  <td style={{ whiteSpace: "nowrap" }}>
                    {s.asof}
                    <div style={{ fontSize: "0.7rem", color: "var(--text-muted)" }}>{scanTime(s.finished_at)}</div>
                  </td>
                  <td>{s.candidates ?? "—"}</td>
                  <td>{s.error ? "—" : (s.hits ?? 0)}</td>
                  <td>
                    {s.error ? <span style={{ color: "var(--red)" }}>tarama hatası</span>
                      : s.deferred && !(s.tickers?.length) ? <span style={{ color: "var(--yellow)" }}>ertelendi ({s.deferred}), yeniden denenecek</span>
                      : !(s.tickers?.length) ? <span style={{ color: "var(--text-muted)" }}>kırılım yok</span>
                      : s.tickers!.map((t) => {
                        const o = OUTCOME[t.outcome] ?? { text: t.outcome, color: "var(--text-muted)" };
                        return (
                          <div key={t.ticker}>
                            <b>{t.ticker}</b> ${t.close.toFixed(2)} · 12 ay {t.ret_12m >= 0 ? "+" : ""}{(100 * t.ret_12m).toFixed(0)}%
                            {" · "}<span style={{ color: o.color }}>{o.text}</span>
                          </div>
                        );
                      })}
                  </td>
                  <td>
                    {!(s.wide?.length) ? <span style={{ color: "var(--text-muted)" }}>—</span>
                      : s.wide!.map((w) => {
                        const o = WIDE_OUTCOME[w.outcome ?? "UNKNOWN"] ?? { text: w.outcome ?? "", color: "var(--text-muted)" };
                        return (
                          <div key={`${w.kind}-${w.ticker}`}>
                            <b>{w.ticker}</b> ${w.close.toFixed(2)} · {WIDE_KIND[w.kind] ?? w.kind}
                            {" · "}<span style={{ color: o.color }}>{o.text}</span>
                          </div>
                        );
                      })}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <div style={{ fontSize: "0.72rem", color: "var(--text-muted)", marginTop: 10, lineHeight: 1.5 }}>
        <b>Tarama saati:</b> her ABD işlem günü kapanıştan yaklaşık 45 dakika sonra kendiliğinden çalışır (Türkiye saatiyle kışın 00:45, yazın 23:45; takılırsa bir saat sonra yeniden denenir).{" "}
        Kural seçicidir: her gece ~100–400 büyük hisse taranır, sıkışmadan sonra hacimli kırılım veren genelde 0–3 tanedir.
        Geçmişte yükseliş aylarında ayda ortalama ~6–10 sinyal çıktı, nakit sınırıyla ~4–6&apos;sı alındı. Düşüş dönemlerinde haftalarca alım olmaması kuralın kendisidir, arıza değildir.
        {" "}<b>Ana kural dışı</b> sütunu, ana kuralın bakmadığı iki türü gösterir: 1 milyar $ altı şirketlerde aynı kırılım ve sıkışma olmadan
        günde en az +%10 / 3 kat hacimle sıçrayan hisseler. Ana kural hesabı bunları almaz. <b>Sıçrama</b> türü, satışı büyüyen şirketlerde ve
        piyasa yükselişteyken <b>ayrı bir sanal hesapta (THR)</b> alınır; emirleri Midas Emirleri sayfasında, sonucu Performans sayfasında.
        Küçük şirket kırılımı yalnız izlenir (Gölge Sinyaller). Geçmiş testte sıçrama hesabı tek başına artıdaydı (+%12 ve +%66) ama endeksin altında kaldı.
      </div>
    </div>
  );
}

const CHECK_STATUS: Record<RuleCheck["status"], { text: string; color: string }> = {
  BEKLIYOR: { text: "Bekliyor", color: "var(--text-muted)" },
  UYUMLU: { text: "Testle uyumlu", color: "var(--green)" },
  ALARM: { text: "Alarm: testten farklı davranıyor", color: "var(--red)" },
};
const FLAG_TEXT: Record<string, string> = {
  MAX_DD: "Hesap düşüşü sınırı (−%25) aşıldı",
  WIN_RATE: "Kazanma oranı beklenen aralığın (%15–35) dışında",
  WINNER_SIZE: "Kazananlar kaybedenlerin 3 katından az kazandırıyor",
};

/** Ana kural canlıda geçmiş testteki gibi mi davranıyor? Canlı ölçüler ↔ 10 yıllık testin iki dönemi. */
function RuleCheckCard({ c }: { c: RuleCheck }) {
  const st = CHECK_STATUS[c.status];
  const num = (v: number | null | undefined, unit = "", digits = 1, sign = false) =>
    v === null || v === undefined ? "—" : `${sign && v > 0 ? "+" : ""}${v.toFixed(digits)}${unit}`;
  const range = (k: string, unit = "", digits = 1, sign = false) => {
    const r = c.reference[k];
    return r ? `${num(r[0], unit, digits, sign)} … ${num(r[1], unit, digits, sign)}` : "—";
  };
  const rows: [string, string, string][] = [
    ["Kazanma oranı", num(c.win_rate_pct, "%", 0), range("win_rate_pct", "%", 0)],
    ["Ortalama kazanç / kayıp", `${num(c.avg_win_pct, "%", 1, true)} / ${num(c.avg_loss_pct, "%")}`, "+18.7% … +33.2% / −5.3% … −4.6%"],
    ["İşlem başı beklenti (R)", num(c.expectancy_r, "R", 2, true), range("expectancy_r", "R", 2, true)],
    ["Ortalama kazanan (R)", num(c.avg_winner_r, "R", 1, true), range("avg_winner_r", "R", 1, true)],
    ["En iyi 5 işlem çıkınca getiri", num(c.top5_excluded_return_pct, "%", 1, true), range("top5_excluded_return_pct", "%", 1, true)],
    ["En büyük düşüş (kapanan işlemler)", num(c.max_dd_pct, "%"), `${range("max_dd_pct", "%")} · sınır ${c.limits.max_dd_pct}%`],
  ];
  return (
    <div className="glass-card" style={{ padding: "18px 22px", marginBottom: 24 }}>
      <div style={{ display: "flex", justifyContent: "space-between", gap: 8, flexWrap: "wrap", marginBottom: 6 }}>
        <div style={{ fontWeight: 700 }}>Kural testteki gibi davranıyor mu?</div>
        <span style={{ fontWeight: 700, fontSize: "0.82rem", color: st.color }}>{st.text}</span>
      </div>
      <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)", marginBottom: 10, lineHeight: 1.6 }}>
        Ana kuralın canlı sanal hesabı, 10 yıllık testin iki dönemiyle yan yana. R = işlemde riske atılan tutarın katı
        (stop olunca yaklaşık −1R). Kapanan işlem: <strong>{c.closed}</strong> / {c.min_trades}; karşılaştırma {c.min_trades} işlemden sonra anlamlı olur.
        {c.flags.length > 0 && <span style={{ color: "var(--red)" }}> {c.flags.map(f => FLAG_TEXT[f] || f).join(" · ")}.</span>}
      </div>
      <div style={{ overflowX: "auto" }}>
        <table className="data-table">
          <thead><tr><th>Ölçü</th><th>Canlı</th><th>Geçmiş test (iki dönem)</th></tr></thead>
          <tbody>
            {rows.map(([k, live, ref]) => (
              <tr key={k}><td>{k}</td><td><strong>{live}</strong></td><td style={{ color: "var(--text-secondary)" }}>{ref}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
      <div style={{ fontSize: "0.72rem", color: "var(--text-muted)", marginTop: 8, lineHeight: 1.5 }}>
        Testte kâr dönem başına yaklaşık 5 işlemden geldi; onlar olmadan sonuç negatifti. Canlıda da çoğu işlemin küçük zararla
        kapanması beklenen davranıştır. Bu kart kuralı değiştirmez ve işlem durdurmaz; yalnız gösterir.
      </div>
    </div>
  );
}

export default function DashboardPage() {
  const { data: perf, isLoading: perfLoading } = usePerformance();          // ana kural hesabı (GRW)
  const { data: perfThr } = usePerformance("THR");                           // sıçrama hesabı
  const { data: perfOld } = usePerformance("LEGACY");                        // eski kurallar (kontrol grubu)
  const { data: pendingCount = 0, isLoading: pendingLoading } = usePending();
  const { data: regime, isLoading: regimeLoading } = useRegime();

  const loading = perfLoading || pendingLoading || regimeLoading;

  if (loading && !perf) return (
    <div style={{ display: "flex", alignItems: "center", justifyContent: "center", minHeight: "60vh", flexDirection: "column", gap: 16 }}>
      <div className="spinner" style={{ width: 40, height: 40 }} />
      <div style={{ color: "var(--text-secondary)", fontSize: "0.875rem" }}>Loading live portfolio...</div>
    </div>
  );

  const s = perf?.summary;
  // Gerçek para = maliyet sonrası (backend net alanı yoksa brüte düşer).
  const netTotal = s ? (s.net_total_pnl_pct ?? s.total_pnl_pct) : 0;
  const openTrades = perf?.open_trades || [];
  const recentClosed = perf?.recent_closed || [];
  // Tablolar üç hesabı birlikte gösterir (rozet hangi hesabın olduğunu söyler); sayılar hesap hesap ayrıdır.
  const allOpen = [...openTrades, ...(perfThr?.open_trades || []), ...(perfOld?.open_trades || [])];
  const allClosed = [...recentClosed, ...(perfThr?.recent_closed || []), ...(perfOld?.recent_closed || [])]
    .sort((a: Trade, b: Trade) => String(b.exit_date || "").localeCompare(String(a.exit_date || "")));
  const accounts: [string, string, PerformanceSummary | undefined][] = [
    ["Ana kural (GRW)", "Büyüyen büyük şirkette hacimli kırılım", s],
    ["Sıçrama hesabı (THR)", "Büyüyen şirkette tek günde %10+ sıçrama", perfThr?.summary],
    ["Eski kurallar (kontrol grubu)", "Kalite puanlı küçük/orta şirket sinyalleri", perfOld?.summary],
  ];

  return (
    <div>
      {/* Header */}
      <div style={{ marginBottom: 28 }}>
        <h1 className="page-title gradient-text">Ana Sayfa</h1>
        <p className="page-subtitle">
          Üç sanal hesap · ana kural: {regime?.entries?.strategy === "LEGACY" ? "eski kurallar" : "büyüme + kırılım (GRW)"} ·
          gerçek emirleri Midas&apos;ta siz verirsiniz (<a href="/orders" style={{ color: "var(--accent)" }}>Midas Emirleri</a>)
        </p>
      </div>

      {/* Market Regime Banner */}
      {regime && (() => {
        const rr = regime.regime;
        const isUnknown = rr === "UNKNOWN";
        const border =
          rr === "BULL" ? "var(--green)"
          : rr === "BEAR" ? "var(--red)"
          : rr === "CAUTION" ? "var(--yellow)"
          : "var(--text-muted)";
        const pillBg =
          rr === "BULL" ? "rgba(34,197,94,0.12)"
          : rr === "BEAR" ? "rgba(239,68,68,0.12)"
          : rr === "CAUTION" ? "rgba(245,158,11,0.12)"
          : "rgba(148,163,184,0.12)";
        const pillColor =
          rr === "BULL" ? "var(--green)"
          : rr === "BEAR" ? "var(--red)"
          : rr === "CAUTION" ? "var(--yellow)"
          : "var(--text-muted)";
        const pillText =
          rr === "BULL" ? "BULL"
          : rr === "BEAR" ? "BEAR"
          : rr === "CAUTION" ? "CAUTION"
          : "BİLİNMİYOR";
        return (
        <div className="glass-card" style={{
          padding: "14px 22px", marginBottom: 20,
          display: "flex", alignItems: "center", gap: 16, flexWrap: "wrap",
          borderLeft: `3px solid ${border}`,
        }}>
          <div style={{ display: "flex", flexDirection: "column", gap: 6, minWidth: 0 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
              <span style={{
                fontSize: "0.8rem", fontWeight: 800, letterSpacing: "0.05em",
                padding: "4px 12px", borderRadius: 6,
                background: pillBg,
                color: pillColor,
              }}>
                {pillText}
              </span>
              {isUnknown ? (
                <span style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
                  Piyasa rejimi okunamadı; skor çarpanı nötr (×1).
                </span>
              ) : regime.confidence === "TENTATIVE" ? (
                <span style={{ fontSize: "0.68rem", color: "var(--text-muted)", background: "rgba(255,255,255,0.06)", padding: "2px 8px", borderRadius: 4 }}>
                  henüz kesinleşmedi
                </span>
              ) : null}
              {/* score_multiplier removed */}
            </div>
            {isUnknown && regime.detect_error ? (
              <span style={{ fontSize: "0.7rem", color: "var(--text-muted)", wordBreak: "break-word" }}>
                {regime.detect_error.length > 160 ? `${regime.detect_error.slice(0, 160)}…` : regime.detect_error}
              </span>
            ) : null}
          </div>
          {!isUnknown ? (
          <div style={{ fontSize: "0.75rem", color: "var(--text-secondary)", display: "flex", gap: 14, flexWrap: "wrap" }}>
            {regime.spy_price != null && regime.spy_price > 0 && <span>SPY ${regime.spy_price.toFixed(2)}</span>}
            {regime.vix != null && regime.vix > 0 && (
              <span style={{ color: regime.vix > 25 ? "var(--red)" : "var(--text-muted)" }}>
                VIX {regime.vix.toFixed(1)}
              </span>
            )}
            {regime.spy_5d_return != null && (
              <span style={{ color: regime.spy_5d_return >= 0 ? "var(--green)" : "var(--red)" }}>
                5d {regime.spy_5d_return >= 0 ? "+" : ""}{regime.spy_5d_return.toFixed(1)}%
              </span>
            )}
            {regime.stale_fallback ? (
              <span style={{ fontSize: "0.68rem", color: "var(--yellow)", opacity: 0.9 }}>
                (önbellek — canlı SPY/VIX alınamadı)
              </span>
            ) : null}
          </div>
          ) : null}
          {(() => {
            const e = regime.entries;
            if (!e) return null;
            const market = e.index === "IWM" ? "Küçük hisse piyasası (IWM)" : "Piyasa (SPY)";
            const rule = e.strategy === "GRW" ? "ana kural (büyüme + kırılım)" : "strateji";
            const state = e.regime === "BEAR" ? "düşüş (BEAR)" : e.regime === "CAUTION" ? "temkinli (CAUTION)"
              : e.regime === "BULL" ? "yükseliş (BULL)" : "belirsiz";
            const last = [...openTrades, ...recentClosed]
              .map((t: Trade) => (t.entry_date || "").slice(0, 10)).filter(Boolean).sort().pop();
            const lastTxt = last ? ` Son alım: ${last}.` : "";
            let color = "var(--text-muted)";
            let text: string | null = null;
            if (e.auto_scan_enabled === false) {
              color = "var(--red)";
              text = "Yeni alım yok: otomatik tarama Ayarlar'da kapalı." + lastTxt;
            } else if (e.status === "BLOCKED") {
              color = "var(--red)";
              text = `Yeni alım yok: ${market} ${state} durumunda, ${rule} ${e.strategy === "GRW" ? "yalnız yükselişte (BULL) alım yapar" : "bu durumda alım yapmaz"}.${lastTxt} `
                + "Tarama ve açık pozisyonların takibi her gece sürüyor; piyasa düzelince alımlar kendiliğinden başlar.";
            } else if (e.status === "LIMITED") {
              color = "var(--yellow)";
              text = `Sınırlı alım: ${market} temkinli (CAUTION) durumda, aynı anda en çok ${e.max_open ?? 1} açık pozisyon.${lastTxt}`;
            } else if (e.status === "UNKNOWN") {
              text = "Alım durumu okunamadı (piyasa verisi henüz gelmedi); sıradaki taramada belli olur.";
            }
            if (!text) return null;
            return (
              <div style={{ flexBasis: "100%", fontSize: "0.8rem", color, lineHeight: 1.5 }}>
                {text}
              </div>
            );
          })()}
        </div>
        );
      })()}

      {regime?.entries?.health && <SystemHealthCard h={regime.entries.health} />}
      {regime && regime.entries?.strategy === "GRW" && regime.regime !== "UNKNOWN" && <GrwScanCard regime={regime} />}
      {perf?.rule_check && <RuleCheckCard c={perf.rule_check} />}

      {s && s.total_trades === 0 && openTrades.length === 0 && (
        <div className="glass-card" style={{ padding: "12px 18px", marginBottom: 16, fontSize: "0.82rem", color: "var(--text-secondary)", lineHeight: 1.6 }}>
          <strong style={{ color: "var(--text-primary)" }}>Neden hepsi sıfır?</strong> Aşağıdaki sayılar yalnız ana kuralın (büyüme + kırılım)
          sanal hesabıdır. Bu hesap 28 Kasım 2026&apos;da açıldı ve piyasa o günden beri yükselişte (BULL) olmadığı için henüz hiç işlem yapmadı;
          sıfırlar arıza değil, &quot;henüz alım yok&quot; demektir. Eski kuralların geçmiş işlemleri{" "}
          <a href="/performance" style={{ color: "var(--accent)", fontWeight: 600 }}>Performans</a> sayfasında
          &quot;Eski kurallar&quot; ve &quot;H6S&quot; sekmelerinde duruyor.
        </div>
      )}

      {/* Üç hesap yan yana */}
      <div className="glass-card" style={{ padding: "16px 22px", marginBottom: 20 }}>
        <h2 style={{ margin: "0 0 4px", fontSize: "1rem", fontWeight: 700 }}>Üç sanal hesap</h2>
        <div style={{ fontSize: "0.78rem", color: "var(--text-muted)", marginBottom: 10 }}>
          Her biri ayrı 10.000 $ ile başladı. Kâr/zarar, kapanan işlemlerin masraf sonrası toplamıdır. Ayrıntı:{" "}
          <a href="/performance" style={{ color: "var(--accent)" }}>Performans</a>.
        </div>
        <div style={{ overflowX: "auto" }}>
          <table className="data-table" style={{ fontSize: "0.8rem", width: "100%" }}>
            <thead>
              <tr><th>Hesap</th><th>Ne alır</th><th>Elde</th><th>Bekleyen alım</th><th>Kapanan</th><th>Kazanan / kaybeden</th><th>Net kâr/zarar</th></tr>
            </thead>
            <tbody>
              {accounts.map(([name, what, a]) => {
                const net = a ? (a.net_total_pnl ?? a.total_pnl) : null;
                return (
                  <tr key={name}>
                    <td style={{ fontWeight: 600 }}>{name}</td>
                    <td style={{ color: "var(--text-muted)" }}>{what}</td>
                    <td>{a ? a.open_trades : "—"}</td>
                    <td>{a ? a.pending_trades : "—"}</td>
                    <td>{a ? a.closed_trades : "—"}</td>
                    <td>{a ? `${a.net_wins ?? a.wins} / ${a.net_losses ?? a.losses}` : "—"}</td>
                    <td style={{ fontWeight: 700, color: net == null || net === 0 ? "var(--text-muted)" : net > 0 ? "var(--green)" : "var(--red)" }}>
                      {net == null ? "—" : `${net >= 0 ? "+" : "−"}$${Math.abs(net).toFixed(2)}`}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Ana kural hesabının ayrıntısı */}
      <div style={{ fontSize: "0.78rem", color: "var(--text-muted)", margin: "0 0 8px 2px" }}>
        Ana kural hesabının ayrıntısı (yüzdeler kapanan işlemlerin toplamıdır):
      </div>
      <div className="metrics-grid">
        <MetricCard
          label="Net kâr/zarar % (masraf sonrası)"
          value={s ? `${netTotal >= 0 ? "+" : ""}${netTotal.toFixed(2)}%` : "—"}
          sub={s ? `İşlem başı ortalama ${(s.net_avg_pnl_pct ?? s.avg_pnl_pct).toFixed(2)}% · masrafsız ${s.total_pnl_pct.toFixed(2)}%` : undefined}
          positive={s ? netTotal >= 0 : undefined}
          icon={s && netTotal >= 0 ? TrendingUp : TrendingDown}
          color={s && netTotal >= 0 ? "green" : "red"}
        />
        <MetricCard label="Kazanan işlem oranı" value={s ? `%${s.net_win_rate ?? s.win_rate}` : "—"} sub={s ? `${s.net_wins ?? s.wins} kazanan / ${s.net_losses ?? s.losses} kaybeden` : "—"} icon={Target} color="blue" />
        <MetricCard label="Elde tutulan" value={s ? `${s.open_trades}` : "—"} sub="açık pozisyon" icon={Activity} color="purple" />
        <MetricCard label="Bekleyen alım" value={`${pendingCount}`} sub="sıradaki açılışta alınır (üç hesap)" icon={Clock} color="yellow" />
        <MetricCard label="Ortalama kazanç" value={s ? `$${s.avg_win.toFixed(2)}` : "—"} sub="kazanan işlem başına" positive={true} icon={TrendingUp} color="green" />
        <MetricCard label="Ortalama kayıp" value={s ? `$${s.avg_loss.toFixed(2)}` : "—"} sub="kaybeden işlem başına" positive={false} icon={TrendingDown} color="red" />
      </div>

      {/* Elde tutulanlar (üç hesap) */}
      <div className="glass-card" style={{ marginBottom: 24, overflow: "hidden" }}>
        <div style={{ padding: "18px 22px", borderBottom: "1px solid var(--border)", display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <h2 style={{ margin: 0, fontSize: "1rem", fontWeight: 700 }}>🟢 Elde tutulan hisseler (üç hesap)</h2>
          <span className="badge badge-blue">{allOpen.length} açık</span>
        </div>
        <div style={{ overflowX: "auto" }}>
          {allOpen.length === 0 ? (
            <div style={{ padding: 32, textAlign: "center", color: "var(--text-muted)" }}>
              Şu an elde hisse yok. Bir alım olduğunda burada stopu ve satış kuralıyla görünür.
            </div>
          ) : (
            <table className="data-table">
              <thead>
                <tr>
                  <th>Hisse · hesap</th><th>Alış günü</th><th>Alış</th><th>Son fiyat</th>
                  <th>Stop</th><th>Ne zaman satılır</th><th>Kâr/zarar</th>
                </tr>
              </thead>
              <tbody>
                {allOpen.map((t: Trade) => {
                  const cp = t.current_price;
                  const trend = ["GRW", "THR"].includes(String(t.strategy || "").toUpperCase());
                  return (
                    <tr key={t.id}>
                      <td><strong style={{ color: "var(--accent)" }}>{t.ticker}</strong><StrategyBadge strategy={t.strategy} /></td>
                      <td style={{ color: "var(--text-muted)", fontSize: "0.8rem" }}>{fmtDate(t.entry_date)}</td>
                      <td>${t.entry_price?.toFixed(2)}</td>
                      <td>
                        {cp != null ? (
                          <span style={{ fontWeight: 700, color: (cp >= (t.entry_price || 0)) ? "var(--green)" : "var(--red)" }}>
                            ${cp.toFixed(2)}
                          </span>
                        ) : <span style={{ color: "var(--text-muted)" }}>—</span>}
                      </td>
                      <td style={{ color: "var(--red)" }}>${t.stop_loss?.toFixed(2)}</td>
                      <td style={{ fontSize: "0.8rem", color: "var(--text-secondary)" }}>
                        {trend ? "Kapanış 50 günlük ortalamanın altına inince, ertesi açılışta"
                          : (t.target ?? 0) > 0 ? <>Hedef <span style={{ color: "var(--green)" }}>${t.target.toFixed(2)}</span> ya da en çok {t.max_hold_days} gün</>
                            : "Kendi kuralıyla (süre dolunca)"}
                      </td>
                      <td><PnlCell pnl={t.unrealized_pnl} pct={t.unrealized_pnl_pct} /></td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </div>
      </div>

      {/* Son kapananlar (üç hesap) */}
      <div className="glass-card" style={{ overflow: "hidden" }}>
        <div style={{ padding: "18px 22px", borderBottom: "1px solid var(--border)", display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <h2 style={{ margin: 0, fontSize: "1rem", fontWeight: 700 }}>📋 Son satılanlar (üç hesap)</h2>
          <a href="/performance" style={{ fontSize: "0.78rem", color: "var(--accent)", textDecoration: "none", opacity: 0.8 }}>
            Tüm geçmiş →
          </a>
        </div>
        <div style={{ overflowX: "auto" }}>
          {allClosed.length === 0 ? (
            <div style={{ padding: 32, textAlign: "center", color: "var(--text-muted)" }}>Henüz satılan işlem yok.</div>
          ) : (
            <table className="data-table">
              <thead>
                <tr>
                  <th>Hisse · hesap</th><th>Alış günü</th><th>Satış günü</th>
                  <th>Alış</th><th>Satış</th><th>Kâr/zarar %</th><th>Neden satıldı</th>
                </tr>
              </thead>
              <tbody>
                {allClosed.slice(0, 8).map((t: Trade) => {
                  const pct = t.realized_pnl_pct;
                  const win = (t.realized_pnl || 0) > 0;
                  const [why, statusColor] = CLOSE_REASON[t.status] ?? [t.status, "badge-blue"];
                  return (
                    <tr key={t.id}>
                      <td><strong>{t.ticker}</strong><StrategyBadge strategy={t.strategy} /></td>
                      <td style={{ color: "var(--text-muted)", fontSize: "0.8rem" }}>{fmtDate(t.entry_date)}</td>
                      <td style={{ color: "var(--text-muted)", fontSize: "0.8rem" }}>{fmtDate(t.exit_date)}</td>
                      <td>${t.entry_price?.toFixed(2)}</td>
                      <td>{t.exit_price != null ? `$${t.exit_price.toFixed(2)}` : "—"}</td>
                      <td style={{ color: win ? "var(--green)" : "var(--red)", fontWeight: 600 }}>
                        {pct != null ? `${win ? "+" : ""}${pct.toFixed(2)}%` : "—"}
                      </td>
                      <td><span className={`badge ${statusColor}`}>{why}</span></td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </div>
  );
}
