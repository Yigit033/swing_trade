"use client";
/** Hisse Sorgula: gölgedeki 12 kural bu hisse için ne diyor (api/rule_lookup.py). Yalnız gösterir. */
import type { RuleLookup, RuleVerdict } from "@/lib/api";
import { RULES, ruleName } from "@/lib/rules";

const VERDICT: Record<RuleVerdict, { text: string; color: string }> = {
    BUY: { text: "AL · sıradaki açılışta", color: "var(--green)" },
    NO: { text: "Almaz", color: "var(--text-muted)" },
    PAST: { text: "Alış günü geçti", color: "var(--yellow)" },
    INFO: { text: "Bilgi", color: "var(--accent)" },
    UNKNOWN: { text: "Karar verilemedi", color: "var(--yellow)" },
};
const REGIME: Record<string, string> = { BULL: "yükseliş", CAUTION: "temkinli", BEAR: "düşüş" };
const STATUS: Record<string, string> = { PENDING: "alış bekliyor", OPEN: "elde", CLOSED: "satıldı", SKIPPED: "alınmadı" };
const money = (v?: number | null) => v == null ? "bilinmiyor" : v >= 1e9 ? `${(v / 1e9).toFixed(1)} milyar $` : `${(v / 1e6).toFixed(0)} milyon $`;

export function RuleVerdicts({ v }: { v: RuleLookup }) {
    if (v.error || !v.rules) {
        return (
            <div className="glass-card" style={{ padding: "14px 18px", marginBottom: 10, borderLeft: "3px solid var(--yellow)", fontSize: "0.85rem" }}>
                <strong>{v.ticker}: kurallar sorgulanamadı.</strong> {v.error ?? "Bilinmeyen hata."}
            </div>
        );
    }
    const buys = v.buys ?? [];
    return (
        <div className="glass-card" style={{ padding: "16px 20px", marginBottom: 10, borderLeft: `3px solid ${buys.length ? "var(--green)" : "var(--border)"}` }}>
            <div style={{ display: "flex", gap: 12, alignItems: "baseline", flexWrap: "wrap" }}>
                <strong style={{ fontSize: "1.15rem" }}>{v.ticker}</strong>
                <span style={{ fontWeight: 700, color: buys.length ? "var(--green)" : "var(--text-secondary)" }}>
                    {buys.length
                        ? `${buys.length} kural AL diyor: ${buys.map(ruleName).join(", ")}`
                        : "Bugün hiçbir kural AL demiyor"}
                </span>
            </div>
            <div style={{ fontSize: "0.78rem", color: "var(--text-muted)", margin: "4px 0 12px", lineHeight: 1.6 }}>
                {v.bar_date} kapanışı ${v.close?.toFixed(2)} · piyasa değeri {money(v.cap)}
                {v.ret_12m != null && <> · son 12 ay %{(100 * v.ret_12m).toFixed(0)}</>}
                {" · "}piyasa (SPY): {v.spy ? REGIME[v.spy] ?? v.spy : "bilinmiyor"} · küçük şirket endeksi (IWM): {v.iwm ? REGIME[v.iwm] ?? v.iwm : "bilinmiyor"}
            </div>
            <div style={{ overflowX: "auto" }}>
                <table className="data-table" style={{ width: "100%", fontSize: "0.8rem" }}>
                    <thead>
                        <tr><th>Kural</th><th>Karar</th><th>Şartlar (✓ tuttu · ✗ tutmadı · ? bilinmiyor)</th><th>Alırsa ne olur</th></tr>
                    </thead>
                    <tbody>
                        {v.rules.map(r => {
                            const rule = RULES[r.code];
                            const vd = VERDICT[r.verdict] ?? VERDICT.UNKNOWN;
                            return (
                                <tr key={r.code} style={{ verticalAlign: "top" }}>
                                    <td style={{ whiteSpace: "nowrap" }}>
                                        <div style={{ fontWeight: 600 }}>{ruleName(r.code)}</div>
                                        <div style={{ color: "var(--text-muted)", fontSize: "0.7rem" }}>{r.code}{rule?.money ? " · paralı hesabı var" : ""}</div>
                                    </td>
                                    <td style={{ whiteSpace: "nowrap", fontWeight: 700, color: vd.color }}>{vd.text}</td>
                                    <td style={{ minWidth: 320 }}>
                                        {r.steps.map((s, i) => (
                                            <div key={i} style={{ lineHeight: 1.5 }}>
                                                <span style={{ fontWeight: 700, color: s.ok === true ? "var(--green)" : s.ok === false ? "var(--red)" : "var(--yellow)" }}>
                                                    {s.ok === true ? "✓" : s.ok === false ? "✗" : "?"}
                                                </span>{" "}
                                                {s.label}
                                                {s.detail && <span style={{ color: "var(--text-muted)" }}> — {s.detail}</span>}
                                            </div>
                                        ))}
                                    </td>
                                    <td style={{ minWidth: 220, maxWidth: 320, color: "var(--text-muted)", fontSize: "0.76rem" }}>
                                        {r.verdict === "BUY" && rule && <div style={{ color: "var(--text-secondary)" }}>{rule.buys}</div>}
                                        {r.note || rule?.sells}
                                    </td>
                                </tr>
                            );
                        })}
                    </tbody>
                </table>
            </div>
            {(v.ledger?.length ?? 0) > 0 && (
                <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)", marginTop: 10, lineHeight: 1.6 }}>
                    <b>Bu hisse gölge defterinde:</b>{" "}
                    {v.ledger!.map((l, i) => (
                        <span key={i}>
                            {i > 0 && " · "}{ruleName(l.strategy)} {l.signal_date}: {STATUS[l.status] ?? l.status}
                            {l.net_pct != null && ` (%${l.net_pct > 0 ? "+" : ""}${l.net_pct.toFixed(1)})`}
                        </span>
                    ))}
                </div>
            )}
            <div style={{ fontSize: "0.72rem", color: "var(--text-muted)", marginTop: 10, lineHeight: 1.55 }}>
                Kurallar gece koşusundaki aynı hesapla, son kapanışa göre soruldu; bu sorgu kayıt yazmaz ve işlem açmaz.
                Farklar: piyasa değeri Yahoo&apos;dan gelir (gece koşusu Finviz kullanır); hesabın nakdine ve hissenin zaten elde olup olmadığına bakılmaz.
                &quot;AL&quot; yalnız sinyal günü geçerlidir: kural sinyalin ertesi açılışında alır, sonraki günlerde almaz.
            </div>
        </div>
    );
}
