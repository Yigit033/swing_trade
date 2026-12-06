"use client";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import {
    LayoutDashboard, Search, TrendingUp, Clock, BarChart3,
    LineChart, MessageSquare, Zap, FlaskConical, X, LogOut, Settings, BookOpen,
    Target, PanelLeftClose, PanelLeftOpen, Ghost, ClipboardList, ListChecks,
} from "lucide-react";
import { createSupabaseClient } from "@/lib/supabase/client";

interface SidebarProps {
    isOpen?: boolean;
    onClose?: () => void;
    isMobile?: boolean;
    collapsed?: boolean;
    onToggleCollapse?: () => void;
}

// Gruplar "Nasıl çalışır?" sayfasındaki sayfa tablosuyla aynı (how-it-works/page.tsx PAGES) — birlikte güncelle.
const navGroups = [
    { title: "Her gün", items: [
        { href: "/", label: "Ana Sayfa", icon: LayoutDashboard },
        { href: "/orders", label: "Midas Emirleri", icon: ClipboardList },
        { href: "/scans", label: "Tarama Ayrıntısı", icon: ListChecks },
        { href: "/trades", label: "Sanal İşlemler", icon: TrendingUp },
        { href: "/pending", label: "Bekleyen Alımlar", icon: Clock },
        { href: "/performance", label: "Performans", icon: BarChart3 },
        { href: "/how-it-works", label: "Nasıl çalışır?", icon: BookOpen },
    ] },
    { title: "İzleme ve araçlar", items: [
        { href: "/shadow", label: "Gölge Sinyaller", icon: Ghost },
        { href: "/lookup", label: "Hisse Sorgula", icon: Zap },
        { href: "/charts", label: "Grafikler", icon: LineChart },
        { href: "/chat", label: "Yapay Zekâ", icon: MessageSquare },
        { href: "/settings", label: "Ayarlar", icon: Settings },
    ] },
    { title: "Eski kurallar (kontrol grubu)", items: [
        { href: "/scanner", label: "Tarayıcı", icon: Search },
        { href: "/scanner/history", label: "Tarama Geçmişi", icon: Clock },
        { href: "/edge", label: "Sinyal Karnesi", icon: Target },
        { href: "/backtest", label: "Geçmiş Test", icon: FlaskConical },
    ] },
];

export default function Sidebar({ isOpen = false, onClose, isMobile = false, collapsed = false, onToggleCollapse }: SidebarProps) {
    const pathname = usePathname();
    const router = useRouter();
    const supabase = createSupabaseClient();

    const handleSignOut = async () => {
        if (supabase) {
            await supabase.auth.signOut();
            router.push("/login");
            router.refresh();
        }
    };

    const isCollapsed = collapsed && !isMobile;

    return (
        <aside className={`sidebar ${isMobile && isOpen ? "sidebar-open" : ""} ${isCollapsed ? "sidebar-collapsed" : ""}`}>
            {/* Logo */}
            <div className="sidebar-header">
                <div className="sidebar-logo">
                    <div className="sidebar-logo-icon">📈</div>
                    {!isCollapsed && (
                        <div className="sidebar-logo-text">
                            <div style={{ fontWeight: 800, fontSize: "0.95rem", letterSpacing: "-0.02em" }}>
                                Swing Trade
                            </div>
                            <div style={{ fontSize: "0.65rem", color: "var(--text-muted)", letterSpacing: "0.06em" }}>
                                AI DASHBOARD
                            </div>
                        </div>
                    )}
                </div>
                {isMobile && onClose ? (
                    <button type="button" onClick={onClose} aria-label="Close menu" className="sidebar-close-btn">
                        <X size={20} />
                    </button>
                ) : (
                    !isMobile && onToggleCollapse && (
                        <button
                            type="button"
                            onClick={onToggleCollapse}
                            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
                            className="sidebar-toggle-btn"
                            title={collapsed ? "Genişlet" : "Daralt"}
                        >
                            {collapsed ? <PanelLeftOpen size={16} /> : <PanelLeftClose size={16} />}
                        </button>
                    )
                )}
            </div>

            {/* Live indicator */}
            <div className="sidebar-live-indicator">
                <span className="live-dot" />
                {!isCollapsed && <span>Sanal hesap · canlı veri</span>}
            </div>

            {/* Nav */}
            <nav style={{ flex: 1, padding: "8px 0", overflowY: "auto" }}>
                {navGroups.map(({ title, items }, gi) => (
                    <div key={title}>
                        {isCollapsed ? (
                            gi > 0 && <div style={{ height: 1, margin: "8px 12px", background: "var(--border)" }} />
                        ) : (
                            <div style={{
                                padding: gi > 0 ? "14px 18px 4px" : "4px 18px 4px", fontSize: "0.62rem", fontWeight: 700,
                                letterSpacing: "0.08em", textTransform: "uppercase", color: "var(--text-muted)",
                            }}>
                                {title}
                            </div>
                        )}
                        {items.map(({ href, label, icon: Icon }) => {
                    // En uzun eşleşen yol kazanır: /scanner/history açıkken /scanner seçili görünmesin.
                    const active = pathname === href || (href !== "/" && pathname.startsWith(href + "/")
                        && !items.some((o) => o.href !== href && o.href.startsWith(href + "/") && pathname.startsWith(o.href)));
                    return (
                        <Link
                            key={href}
                            href={href}
                            className={`sidebar-nav-item ${active ? "active" : ""}`}
                            onClick={isMobile ? onClose : undefined}
                            title={isCollapsed ? label : undefined}
                        >
                            <Icon size={16} />
                            {!isCollapsed && <span>{label}</span>}
                            {active && !isCollapsed && (
                                <div style={{
                                    marginLeft: "auto", width: 4, height: 4,
                                    borderRadius: "50%", background: "var(--accent)",
                                }} />
                            )}
                        </Link>
                    );
                        })}
                    </div>
                ))}
            </nav>

            {/* Footer */}
            <div className="sidebar-footer">
                {!isCollapsed && (
                    <div style={{ fontSize: "0.7rem", color: "var(--text-muted)", marginBottom: supabase ? 8 : 0 }}>
                        Swing Trade · sanal hesap
                    </div>
                )}
                {supabase && (
                    <button
                        type="button"
                        onClick={handleSignOut}
                        className="sidebar-nav-item"
                        style={{ width: "100%", justifyContent: isCollapsed ? "center" : "flex-start", color: "var(--text-muted)", fontSize: "0.75rem" }}
                        title={isCollapsed ? "Sign Out" : undefined}
                    >
                        <LogOut size={14} />
                        {!isCollapsed && <span>Çıkış yap</span>}
                    </button>
                )}
            </div>
        </aside>
    );
}
