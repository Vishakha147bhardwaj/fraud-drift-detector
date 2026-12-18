"use client";

import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode, type RefObject } from "react";
import { AnimatePresence, MotionConfig, animate, motion, type Variants } from "framer-motion";
import {
  Activity,
  AlertTriangle,
  Banknote,
  Check,
  Copy,
  Cpu,
  Database,
  FileWarning,
  Fuel,
  Gauge,
  Globe,
  LayoutDashboard,
  ListOrdered,
  Moon,
  Radar,
  RefreshCw,
  ScanLine,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Store,
  Sun,
  Tag,
  Target,
} from "lucide-react";

/* ────────────────────────────────────────────────────────────
   Types
   ──────────────────────────────────────────────────────────── */
interface WindowReport {
  kl_score: number;
  drift_detected: boolean;
  fraud_recall: number;
  top_drifting_keywords: [string, number][];
}

interface EvaluationData {
  normal_window: WindowReport;
  drifted_window: WindowReport;
}

type LogKind = "ok" | "alert" | "info" | "report";
interface LogEntry {
  id: number;
  at: Date;
  kind: LogKind;
  text: string;
}

/* ────────────────────────────────────────────────────────────
   Config
   ──────────────────────────────────────────────────────────── */
const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
const SAMPLE_SIZE = 4000;
const MIN_T = 0.005;
const MAX_T = 0.1;
const PRESETS = [0.01, 0.03, 0.05, 0.08];
/** Show sample numbers when the FastAPI backend is unreachable, so the UI never sits empty.
 *  Set to false once the backend is always up. */
const USE_DEMO_FALLBACK = true;

/* ────────────────────────────────────────────────────────────
   Demo data (used only when the backend can't be reached)
   ──────────────────────────────────────────────────────────── */
function demoFor(threshold: number): EvaluationData {
  const normalKL = 0.0124;
  const driftKL = 0.0687;
  return {
    normal_window: {
      kl_score: normalKL,
      drift_detected: normalKL > threshold,
      fraud_recall: 0.912,
      top_drifting_keywords: [
        ["grocery_pos", 0.0041],
        ["gas_transport", 0.0029],
        ["home", 0.0018],
      ],
    },
    drifted_window: {
      kl_score: driftKL,
      drift_detected: driftKL > threshold,
      fraud_recall: 0.583,
      top_drifting_keywords: [
        ["shopping_net", 0.0213],
        ["misc_net", 0.0158],
        ["night_hours", 0.0094],
        ["amt_high", 0.0071],
        ["grocery_pos", 0.0048],
        ["gas_transport", 0.0031],
      ],
    },
  };
}

const DEMO_EXPLANATION = `## Summary
Fraud has moved from in-person POS transactions to card-not-present online categories. The legacy model was trained mostly on POS fraud, so its recall drops sharply on the shifted window.

## Key signals
- **shopping_net** and **misc_net** account for most of the KL contribution, which points to an online-channel attack.
- **night_hours** is rising, which fits automated card-testing scripts.
- Recall fell by about 33 percentage points while volume stayed flat, so the cause is concept drift rather than data loss.

## Recommended actions
- Retrain on a recent window that includes labelled _net fraud.
- Add velocity features per card for online merchants.
- Lower the alert threshold for _net categories until retraining is done.`;

/* ────────────────────────────────────────────────────────────
   Motion
   ──────────────────────────────────────────────────────────── */
const EASE = [0.16, 1, 0.3, 1] as const;

const fadeUp: Variants = {
  hidden: { opacity: 0, y: 14 },
  show: (i: number = 0) => ({
    opacity: 1,
    y: 0,
    transition: { delay: 0.05 * i, duration: 0.6, ease: EASE },
  }),
};

const NAV = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "windows", label: "Windows", icon: Gauge },
  { id: "features", label: "Features", icon: ListOrdered },
  { id: "incident", label: "Incident report", icon: FileWarning },
];

/* ────────────────────────────────────────────────────────────
   Page
   ──────────────────────────────────────────────────────────── */
export default function FraudDriftDashboard() {
  const [dark, setDark] = useState(true);

  const [klThreshold, setKlThreshold] = useState(0.03);
  const [query, setQuery] = useState(0.03); // debounced threshold
  const [reloadKey, setReloadKey] = useState(0);

  const [data, setData] = useState<EvaluationData | null>(null);
  const [syncing, setSyncing] = useState(true);
  const [isDemo, setIsDemo] = useState(false);
  const [updatedAt, setUpdatedAt] = useState<Date | null>(null);

  const [explanation, setExplanation] = useState("");
  const [reportThreshold, setReportThreshold] = useState<number | null>(null);
  const [reportAt, setReportAt] = useState<Date | null>(null);
  const [reportError, setReportError] = useState<string | null>(null);
  const [analyzing, setAnalyzing] = useState(false);

  const [log, setLog] = useState<LogEntry[]>([]);
  const logId = useRef(0);
  const pushLog = useCallback((kind: LogKind, text: string) => {
    logId.current += 1;
    const entry = { id: logId.current, at: new Date(), kind, text };
    setLog((l) => [entry, ...l].slice(0, 6));
  }, []);

  // Theme: dark by default, remembers the user's choice
  useEffect(() => {
    try {
      const saved = localStorage.getItem("drift-theme");
      // eslint-disable-next-line react-hooks/set-state-in-effect
      if (saved) setDark(saved === "dark");
    } catch {
      /* storage unavailable */
    }
  }, []);
  const toggleTheme = () =>
    setDark((d) => {
      const next = !d;
      try {
        localStorage.setItem("drift-theme", next ? "dark" : "light");
      } catch {
        /* storage unavailable */
      }
      return next;
    });

  // Debounce slider so we don't fire one request per step
  useEffect(() => {
    const t = setTimeout(() => setQuery(klThreshold), 300);
    return () => clearTimeout(t);
  }, [klThreshold]);

  // Fetch metrics (abort stale requests so responses can't arrive out of order)
  useEffect(() => {
    const ctrl = new AbortController();
    (async () => {
      setSyncing(true);
      try {
        const res = await fetch(
          `${API_BASE_URL}/api/evaluate?kl_threshold=${query}&sample_size=${SAMPLE_SIZE}`,
          { signal: ctrl.signal }
        );
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const json: EvaluationData = await res.json();
        setData(json);
        setIsDemo(false);
        setUpdatedAt(new Date());
        pushLog(
          json.drifted_window.drift_detected ? "alert" : "ok",
          `Evaluated at t=${query.toFixed(3)}, shifted KL ${json.drifted_window.kl_score.toFixed(4)}`
        );
      } catch (err) {
        if (ctrl.signal.aborted) return;
        console.error("Failed to fetch drift metrics:", err);
        if (USE_DEMO_FALLBACK) {
          setData(demoFor(query));
          setIsDemo(true);
          setUpdatedAt(new Date());
          pushLog("info", `Backend unreachable, sample data at t=${query.toFixed(3)}`);
        }
      } finally {
        if (!ctrl.signal.aborted) setSyncing(false);
      }
    })();
    return () => ctrl.abort();
  }, [query, reloadKey, pushLog]);

  const handleClaudeAnalysis = async () => {
    setAnalyzing(true);
    setExplanation("");
    setReportError(null);
    document.getElementById("incident")?.scrollIntoView({ behavior: "smooth", block: "start" });
    try {
      const res = await fetch(`${API_BASE_URL}/api/explain`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ kl_threshold: query, sample_size: SAMPLE_SIZE }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const json = await res.json();
      setExplanation(json.explanation ?? "");
      setReportThreshold(query);
      setReportAt(new Date());
      pushLog("report", "Incident report generated by Claude");
    } catch {
      if (isDemo) {
        await new Promise((r) => setTimeout(r, 1400));
        setExplanation(DEMO_EXPLANATION);
        setReportThreshold(query);
        setReportAt(new Date());
        pushLog("report", "Sample incident report generated");
      } else {
        setReportError("Couldn't reach the Claude API through the FastAPI backend.");
      }
    } finally {
      setAnalyzing(false);
    }
  };

  const d = data?.drifted_window;
  const n = data?.normal_window;
  const overLimit = d ? d.kl_score / Math.max(query, 1e-6) : 0;
  const recallGap = d && n ? (n.fraud_recall - d.fraud_recall) * 100 : 0;
  const severity: Severity = !d?.drift_detected ? "none" : overLimit >= 2 ? "high" : overLimit >= 1.4 ? "medium" : "low";
  const canGenerate = !!d?.drift_detected && !analyzing;

  return (
    <MotionConfig reducedMotion="user">
      <div className={`${dark ? "theme-dark" : "theme-light"} font-sans min-h-screen bg-[var(--bg)] text-[var(--ink)] antialiased transition-colors duration-300`}>
        <GlobalStyles />
        <div aria-hidden className="dot-grid pointer-events-none fixed inset-0" />

        {/* ── Sidebar ──────────────────────────────── */}
        <aside className="fixed inset-y-0 left-0 z-30 hidden w-64 flex-col frosted border-r border-[var(--line)] lg:flex">
          <div className="flex h-16 items-center gap-3 border-b border-[var(--line)] px-5">
            <LogoMark />
            <div className="leading-tight">
              <p className="text-[15px] font-semibold tracking-tight">Drift Sentinel</p>
              <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--muted)]">Fraud model monitor</p>
            </div>
          </div>

          <nav className="flex-1 space-y-1 p-3">
            <p className="px-3 pb-2 pt-3 font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--muted)]">Monitor</p>
            {NAV.map((item, i) => (
              <a
                key={item.id}
                href={`#${item.id}`}
                className={`group flex items-center gap-3 rounded-lg px-3 py-2 text-sm transition ${
                  i === 0 ? "bg-[var(--hover)] text-[var(--ink)]" : "text-[var(--muted)] hover:bg-[var(--hover)] hover:text-[var(--ink)]"
                }`}
              >
                <item.icon className="h-4 w-4" />
                {item.label}
                {item.id === "incident" && d?.drift_detected && (
                  <span className="ml-auto rounded-full bg-[var(--fraud-soft)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--fraud)]">1</span>
                )}
              </a>
            ))}
          </nav>

          <div className="m-3 rounded-xl border border-[var(--line)] bg-[var(--card)] p-4">
            <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--muted)]">Model</p>
            <dl className="mt-3 space-y-2.5 text-[13px]">
              <div className="flex items-center justify-between gap-2">
                <dt className="flex items-center gap-2 text-[var(--muted)]"><Cpu className="h-3.5 w-3.5" />Classifier</dt>
                <dd>Legacy</dd>
              </div>
              <div className="flex items-center justify-between gap-2">
                <dt className="flex items-center gap-2 text-[var(--muted)]"><Database className="h-3.5 w-3.5" />Dataset</dt>
                <dd>Kaggle CC</dd>
              </div>
              <div className="flex items-center justify-between gap-2">
                <dt className="flex items-center gap-2 text-[var(--muted)]"><ScanLine className="h-3.5 w-3.5" />Sample</dt>
                <dd className="font-mono">{SAMPLE_SIZE.toLocaleString()}</dd>
              </div>
            </dl>
            <div className="mt-4 flex items-center gap-2 border-t border-[var(--line)] pt-3 font-mono text-[11px] text-[var(--muted)]">
              <StatusDot state={isDemo ? "warn" : syncing ? "busy" : "ok"} />
              <span className="truncate">{API_BASE_URL.replace(/^https?:\/\//, "")}</span>
            </div>
          </div>
        </aside>

        <div className="relative lg:pl-64">
          {/* ── Top bar ──────────────────────────────── */}
          <header className="frosted sticky top-0 z-20 border-b border-[var(--line)]">
            <div className="flex h-16 items-center justify-between gap-3 px-4 sm:px-6">
              <div className="flex min-w-0 items-center gap-3">
                <span className="lg:hidden"><LogoMark /></span>
                <div className="min-w-0">
                  <p className="hidden font-mono text-[11px] text-[var(--muted)] sm:block">fraud-detector / drift / overview</p>
                  <h1 className="truncate text-[15px] font-semibold tracking-tight sm:text-base">Concept drift monitor</h1>
                </div>
              </div>
              <div className="flex items-center gap-2">
                <span className="hidden items-center gap-2 rounded-full border border-[var(--line)] px-3 py-1.5 font-mono text-[11px] text-[var(--muted)] md:inline-flex">
                  <StatusDot state={isDemo ? "warn" : syncing ? "busy" : "ok"} />
                  {isDemo ? "Sample data" : syncing ? "Syncing" : `Updated ${updatedAt ? formatTime(updatedAt) : ""}`}
                </span>
                <IconButton label="Refresh" onClick={() => setReloadKey((k) => k + 1)}>
                  <RefreshCw className={`h-4 w-4 ${syncing ? "animate-spin" : ""}`} />
                </IconButton>
                <IconButton label={dark ? "Switch to light mode" : "Switch to dark mode"} onClick={toggleTheme}>
                  <AnimatePresence mode="wait" initial={false}>
                    <motion.span
                      key={dark ? "moon" : "sun"}
                      initial={{ rotate: -60, opacity: 0 }}
                      animate={{ rotate: 0, opacity: 1 }}
                      exit={{ rotate: 60, opacity: 0 }}
                      transition={{ duration: 0.25 }}
                      className="grid place-items-center"
                    >
                      {dark ? <Moon className="h-4 w-4" /> : <Sun className="h-4 w-4" />}
                    </motion.span>
                  </AnimatePresence>
                </IconButton>
                <button
                  onClick={handleClaudeAnalysis}
                  disabled={!canGenerate}
                  className="ai-btn inline-flex h-9 items-center gap-2 rounded-lg px-3.5 text-sm font-medium text-white transition disabled:cursor-not-allowed disabled:opacity-40"
                >
                  {analyzing ? <RefreshCw className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
                  <span className="hidden sm:inline">{analyzing ? "Analyzing" : "Generate report"}</span>
                </button>
              </div>
            </div>
            {/* mobile section nav */}
            <div className="no-scrollbar flex gap-1 overflow-x-auto px-4 pb-2 lg:hidden">
              {NAV.map((item) => (
                <a key={item.id} href={`#${item.id}`} className="shrink-0 rounded-full border border-[var(--line)] px-3 py-1 text-xs text-[var(--muted)]">
                  {item.label}
                </a>
              ))}
            </div>
          </header>

          <main className="relative mx-auto max-w-[1440px] space-y-4 p-4 sm:space-y-5 sm:p-6">
            <AnimatePresence>
              {isDemo && (
                <motion.div
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: "auto" }}
                  exit={{ opacity: 0, height: 0 }}
                  className="overflow-hidden"
                >
                  <div className="flex items-start gap-2.5 rounded-xl border border-[var(--warn-line)] bg-[var(--warn-soft)] px-4 py-2.5 text-[13px] text-[var(--warn)]">
                    <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                    <span>
                      Can&apos;t reach <code className="font-mono text-xs">{API_BASE_URL}</code>, so you&apos;re seeing sample data.
                    </span>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>

            {!data || !d || !n ? (
              <SkeletonDashboard />
            ) : (
              <motion.div initial="hidden" animate="show" className="space-y-4 sm:space-y-5">
                {/* ── Banner ──────────────────────────── */}
                <motion.section id="overview" variants={fadeUp} custom={0} className="relative scroll-mt-28 overflow-hidden rounded-2xl border border-[var(--line)]">
                  <div className="absolute inset-0">
                    <TransactionStream fraudRatio={d.drift_detected ? Math.min(0.32, 0.06 + 0.06 * overLimit) : 0.03} shift={Math.min(1, (d.kl_score - n.kl_score) / Math.max(query * 2.5, 1e-6))} />
                  </div>
                  <div className="pointer-events-none absolute inset-0 bg-gradient-to-r from-[#05070B]/90 via-[#05070B]/55 to-transparent" />
                  <div className="relative flex min-h-[240px] flex-col justify-between gap-6 p-6 sm:p-8 lg:flex-row lg:items-end">
                    <div className="max-w-xl text-[#E8ECF4]">
                      <SeverityBadge severity={severity} />
                      <h2 className="mt-4 text-2xl font-semibold leading-tight tracking-tight sm:text-[32px]">
                        {d.drift_detected ? "Live fraud no longer matches the training data" : "Live transactions match the training data"}
                      </h2>
                      <p className="mt-2 text-sm leading-relaxed text-white/65 sm:text-[15px]">
                        The shifted window is at <span className="font-mono text-white">{overLimit.toFixed(2)}×</span> the alert threshold.
                        Legacy recall is {recallGap >= 0 ? "down" : "up"}{" "}
                        <span className="font-mono text-white">{Math.abs(recallGap).toFixed(1)} pp</span> compared with the baseline window.
                      </p>
                    </div>
                    <div className="grid grid-cols-3 gap-px overflow-hidden rounded-xl border border-white/10 bg-white/10 text-[#E8ECF4] backdrop-blur-md">
                      {[
                        { k: "Shifted KL", v: <AnimatedNumber value={d.kl_score} decimals={4} />, c: d.drift_detected ? "text-[#FF6B7A]" : "text-[#3DE0C0]" },
                        { k: "vs limit", v: <><AnimatedNumber value={overLimit} decimals={2} />×</>, c: "" },
                        { k: "Recall", v: <><AnimatedNumber value={d.fraud_recall * 100} decimals={1} />%</>, c: "" },
                      ].map((m) => (
                        <div key={m.k} className="bg-[#05070B]/60 px-4 py-3 sm:px-5">
                          <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-white/50">{m.k}</p>
                          <p className={`mt-1 font-mono text-lg font-medium tabular-nums sm:text-xl ${m.c}`}>{m.v}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                </motion.section>

                {/* ── KPI cards ───────────────────────── */}
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
                  <KpiCard
                    i={1}
                    icon={<Activity className="h-4 w-4" />}
                    label="Baseline KL"
                    value={<AnimatedNumber value={n.kl_score} decimals={4} />}
                    sub="Window I · point of sale"
                    tone={n.drift_detected ? "fraud" : "safe"}
                    meter={{ value: n.kl_score, threshold: query }}
                  />
                  <KpiCard
                    i={2}
                    icon={<Gauge className="h-4 w-4" />}
                    label="Shifted KL"
                    value={<AnimatedNumber value={d.kl_score} decimals={4} />}
                    sub="Window II · online"
                    tone={d.drift_detected ? "fraud" : "safe"}
                    meter={{ value: d.kl_score, threshold: query }}
                  />
                  <KpiCard
                    i={3}
                    icon={<Target className="h-4 w-4" />}
                    label="Fraud recall"
                    value={<><AnimatedNumber value={d.fraud_recall * 100} decimals={1} />%</>}
                    sub={`${recallGap >= 0 ? "−" : "+"}${Math.abs(recallGap).toFixed(1)} pp vs ${(n.fraud_recall * 100).toFixed(1)}% baseline`}
                    tone={recallGap > 5 ? "warn" : "safe"}
                    recall={{ before: n.fraud_recall, after: d.fraud_recall }}
                  />
                  <KpiCard
                    i={4}
                    icon={<ShieldCheck className="h-4 w-4" />}
                    label="Active alerts"
                    value={<>{[n, d].filter((w) => w.drift_detected).length}<span className="text-[var(--muted)]"> / 2</span></>}
                    sub={`windows above t = ${query.toFixed(3)}`}
                    tone={n.drift_detected || d.drift_detected ? "fraud" : "safe"}
                    segments={[n.drift_detected, d.drift_detected]}
                  />
                </div>

                {/* ── Windows + radar ─────────────────── */}
                <div className="grid grid-cols-1 gap-4 sm:gap-5 xl:grid-cols-3 [&>*]:min-w-0">
                  <motion.div id="windows" variants={fadeUp} custom={5} className="scroll-mt-28 xl:col-span-2">
                    <WindowsPanel data={data} threshold={query} />
                  </motion.div>
                  <motion.div variants={fadeUp} custom={6}>
                    <Panel
                      title="Drift radar"
                      description="Drifting features, plotted by KL contribution"
                      icon={<Radar className="h-4 w-4" />}
                    >
                      <div className="relative mx-auto aspect-square w-full max-w-[360px]">
                        <DriftRadar keywords={d.top_drifting_keywords} dark={dark} />
                      </div>
                      <div className="mt-3 flex flex-wrap items-center justify-center gap-4 text-[11px] text-[var(--muted)]">
                        <Legend color="var(--fraud)" label="High" />
                        <Legend color="var(--warn)" label="Medium" />
                        <Legend color="var(--safe)" label="Low" />
                        <span className="font-mono">outer ring = strongest</span>
                      </div>
                    </Panel>
                  </motion.div>
                </div>

                {/* ── Features + controls ─────────────── */}
                <div className="grid grid-cols-1 gap-4 sm:gap-5 xl:grid-cols-3 [&>*]:min-w-0">
                  <motion.div id="features" variants={fadeUp} custom={7} className="scroll-mt-28 xl:col-span-2">
                    <FeatureTable keywords={d.top_drifting_keywords} />
                  </motion.div>
                  <motion.div variants={fadeUp} custom={8} className="flex flex-col gap-4 sm:gap-5">
                    <ThresholdPanel value={klThreshold} onChange={setKlThreshold} kl={d.kl_score} />
                    <ActivityPanel log={log} />
                  </motion.div>
                </div>

                {/* ── Incident report ─────────────────── */}
                <motion.div id="incident" variants={fadeUp} custom={9} className="scroll-mt-28">
                  <IncidentPanel
                    data={data}
                    severity={severity}
                    explanation={explanation}
                    reportThreshold={reportThreshold}
                    reportAt={reportAt}
                    currentThreshold={query}
                    error={reportError}
                    analyzing={analyzing}
                    isDemo={isDemo}
                    canGenerate={canGenerate}
                    onGenerate={handleClaudeAnalysis}
                  />
                </motion.div>
              </motion.div>
            )}

            <footer className="flex flex-wrap items-center justify-between gap-2 pt-2 font-mono text-[11px] text-[var(--muted)]">
              <span>KL divergence · sample size {SAMPLE_SIZE.toLocaleString()} per window</span>
              <span>Drift Sentinel</span>
            </footer>
          </main>
        </div>
      </div>
    </MotionConfig>
  );
}

/* ────────────────────────────────────────────────────────────
   Shared building blocks
   ──────────────────────────────────────────────────────────── */
type Tone = "fraud" | "safe" | "warn" | "ai";
type Severity = "none" | "low" | "medium" | "high";

const TONE_TEXT: Record<Tone, string> = {
  fraud: "text-[var(--fraud)]",
  safe: "text-[var(--safe)]",
  warn: "text-[var(--warn)]",
  ai: "text-[var(--ai)]",
};
const TONE_BG: Record<Tone, string> = {
  fraud: "bg-[var(--fraud-soft)] text-[var(--fraud)]",
  safe: "bg-[var(--safe-soft)] text-[var(--safe)]",
  warn: "bg-[var(--warn-soft)] text-[var(--warn)]",
  ai: "bg-[var(--ai-soft)] text-[var(--ai)]",
};

function Panel({
  title,
  description,
  icon,
  action,
  children,
  className = "",
  bodyClassName = "p-5",
}: {
  title: string;
  description?: ReactNode;
  icon?: ReactNode;
  action?: ReactNode;
  children: ReactNode;
  className?: string;
  bodyClassName?: string;
}) {
  return (
    <section className={`panel flex h-full flex-col rounded-2xl ${className}`}>
      <div className="flex items-start justify-between gap-3 border-b border-[var(--line)] px-5 py-4">
        <div className="flex items-start gap-3">
          {icon && (
            <span className="mt-0.5 grid h-7 w-7 shrink-0 place-items-center rounded-lg border border-[var(--line)] bg-[var(--hover)] text-[var(--muted)]">
              {icon}
            </span>
          )}
          <div>
            <h3 className="text-sm font-semibold tracking-tight">{title}</h3>
            {description && <p className="mt-0.5 text-[12.5px] text-[var(--muted)]">{description}</p>}
          </div>
        </div>
        {action}
      </div>
      <div className={`flex-1 ${bodyClassName}`}>{children}</div>
    </section>
  );
}

function KpiCard({
  i,
  icon,
  label,
  value,
  sub,
  tone,
  meter,
  recall,
  segments,
}: {
  i: number;
  icon: ReactNode;
  label: string;
  value: ReactNode;
  sub: string;
  tone: Tone;
  meter?: { value: number; threshold: number };
  recall?: { before: number; after: number };
  segments?: boolean[];
}) {
  return (
    <motion.div variants={fadeUp} custom={i} className={`panel kpi group relative overflow-hidden rounded-2xl p-5 kpi-${tone}`}>
      <div className="flex items-center justify-between">
        <span className="flex items-center gap-2 text-[13px] text-[var(--muted)]">
          <span className={TONE_TEXT[tone]}>{icon}</span>
          {label}
        </span>
        <span className={`rounded-md px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider ${TONE_BG[tone]}`}>
          {tone === "fraud" ? "Alert" : tone === "warn" ? "Watch" : "OK"}
        </span>
      </div>
      <p className="mt-3 font-mono text-[28px] font-medium leading-none tracking-tight tabular-nums">{value}</p>
      <p className="mt-2 text-xs text-[var(--muted)]">{sub}</p>

      {/* mini visual */}
      <div className="mt-4">
        {meter && <ThresholdMeter value={meter.value} threshold={meter.threshold} />}
        {recall && (
          <div className="space-y-1.5">
            {[
              { k: "base", v: recall.before, c: "bg-[var(--muted-bar)]" },
              { k: "live", v: recall.after, c: "bg-[var(--warn)]" },
            ].map((r) => (
              <div key={r.k} className="flex items-center gap-2">
                <span className="w-7 font-mono text-[10px] text-[var(--muted)]">{r.k}</span>
                <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-[var(--track)]">
                  <motion.div
                    className={`h-full rounded-full ${r.c}`}
                    initial={{ width: 0 }}
                    animate={{ width: `${r.v * 100}%` }}
                    transition={{ duration: 1, ease: EASE }}
                  />
                </div>
              </div>
            ))}
          </div>
        )}
        {segments && (
          <div className="flex gap-1.5">
            {segments.map((on, j) => (
              <div key={j} className="flex-1">
                <div className={`h-1.5 rounded-full ${on ? "bg-[var(--fraud)] glow-fraud" : "bg-[var(--track)]"}`} />
                <p className="mt-1.5 font-mono text-[10px] text-[var(--muted)]">Window {j === 0 ? "I" : "II"}</p>
              </div>
            ))}
          </div>
        )}
      </div>
    </motion.div>
  );
}

function ThresholdMeter({ value, threshold }: { value: number; threshold: number }) {
  const scale = threshold * 2.5;
  const pct = Math.min(100, (value / scale) * 100);
  const tPct = (threshold / scale) * 100;
  const over = value > threshold;
  return (
    <div>
      <div className="relative h-1.5 rounded-full bg-[var(--track)]">
        <motion.div
          className={`absolute inset-y-0 left-0 rounded-full ${over ? "bg-[var(--fraud)] glow-fraud" : "bg-[var(--safe)]"}`}
          initial={{ width: 0 }}
          animate={{ width: `${pct}%` }}
          transition={{ duration: 1, ease: EASE }}
        />
        <motion.span
          className="absolute -top-1 h-3.5 w-px bg-[var(--ink)]"
          initial={false}
          animate={{ left: `${tPct}%` }}
        />
      </div>
      <div className="mt-1.5 flex justify-between font-mono text-[10px] text-[var(--muted)]">
        <span>0</span>
        <span>limit {threshold.toFixed(3)}</span>
        <span>{scale.toFixed(3)}</span>
      </div>
    </div>
  );
}

function SeverityBadge({ severity }: { severity: Severity }) {
  const map: Record<Severity, { label: string; cls: string }> = {
    none: { label: "No drift", cls: "border-[#3DE0C0]/30 bg-[#3DE0C0]/10 text-[#3DE0C0]" },
    low: { label: "Low severity drift", cls: "border-[#F5B544]/30 bg-[#F5B544]/10 text-[#F5B544]" },
    medium: { label: "Medium severity drift", cls: "border-[#FF8A5C]/30 bg-[#FF8A5C]/10 text-[#FF8A5C]" },
    high: { label: "High severity drift", cls: "border-[#FF6B7A]/35 bg-[#FF6B7A]/10 text-[#FF6B7A]" },
  };
  const s = map[severity];
  return (
    <span className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 font-mono text-[11px] uppercase tracking-[0.12em] ${s.cls}`}>
      <span className="relative flex h-1.5 w-1.5">
        {severity !== "none" && <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-current opacity-70" />}
        <span className="relative inline-flex h-1.5 w-1.5 rounded-full bg-current" />
      </span>
      {s.label}
    </span>
  );
}

function IconButton({ children, label, onClick }: { children: ReactNode; label: string; onClick: () => void }) {
  return (
    <button
      onClick={onClick}
      aria-label={label}
      title={label}
      className="grid h-9 w-9 place-items-center rounded-lg border border-[var(--line)] text-[var(--muted)] transition hover:bg-[var(--hover)] hover:text-[var(--ink)]"
    >
      {children}
    </button>
  );
}

function Legend({ color, label }: { color: string; label: string }) {
  return (
    <span className="flex items-center gap-1.5">
      <span className="h-2 w-2 rounded-full" style={{ background: color, boxShadow: `0 0 8px ${color}` }} />
      {label}
    </span>
  );
}

/* ────────────────────────────────────────────────────────────
   Windows panel: KL bars, threshold, comparison table
   ──────────────────────────────────────────────────────────── */
function WindowsPanel({ data, threshold }: { data: EvaluationData; threshold: number }) {
  const windows = [
    { key: "I", name: "Baseline", channel: "Point of sale", r: data.normal_window },
    { key: "II", name: "Shifted", channel: "Online (_net)", r: data.drifted_window },
  ];
  const max = Math.max(threshold * 1.4, ...windows.map((w) => w.r.kl_score * 1.12), 0.01);
  const tPos = (threshold / max) * 100;
  const topFeature = (r: WindowReport) => r.top_drifting_keywords[0]?.[0] ?? "–";

  return (
    <Panel
      title="Window comparison"
      description="KL divergence of each live window against the training distribution"
      icon={<Gauge className="h-4 w-4" />}
      action={
        <div className="hidden items-center gap-3 text-[11px] text-[var(--muted)] sm:flex">
          <Legend color="var(--safe)" label="Within limit" />
          <Legend color="var(--fraud)" label="Drift" />
        </div>
      }
    >
      {/* bars */}
      <div className="relative space-y-4 pt-6">
        <div className="pointer-events-none absolute -bottom-2 top-0 left-[96px] right-[72px] z-10 sm:left-[150px]">
          <motion.div
            className="absolute inset-y-0 border-l border-dashed border-[var(--line-strong)]"
            initial={false}
            animate={{ left: `${tPos}%` }}
            transition={{ duration: 0.6, ease: EASE }}
          >
            <span className="absolute -top-1 -translate-x-1/2 whitespace-nowrap rounded bg-[var(--ink)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--bg)]">
              t {threshold.toFixed(3)}
            </span>
          </motion.div>
        </div>
        {windows.map((w, i) => (
          <div key={w.key} className="flex items-center gap-4 pt-2">
            <div className="w-20 shrink-0 sm:w-[134px]">
              <p className="text-sm font-medium">
                <span className="mr-1.5 font-mono text-[11px] text-[var(--muted)]">{w.key}</span>
                {w.name}
              </p>
              <p className="hidden text-xs text-[var(--muted)] sm:block">{w.channel}</p>
            </div>
            <div className="relative h-8 flex-1 overflow-hidden rounded-md bg-[var(--track)]">
              <motion.div
                className={`absolute inset-y-0 left-0 rounded-md ${w.r.drift_detected ? "bar-fraud" : "bar-safe"}`}
                initial={{ width: 0 }}
                animate={{ width: `${(w.r.kl_score / max) * 100}%` }}
                transition={{ duration: 1, delay: 0.1 + i * 0.08, ease: EASE }}
              />
            </div>
            <span className={`w-14 shrink-0 text-right font-mono text-[13px] tabular-nums ${w.r.drift_detected ? "text-[var(--fraud)]" : ""}`}>
              <AnimatedNumber value={w.r.kl_score} decimals={4} />
            </span>
          </div>
        ))}
      </div>

      {/* table */}
      <div className="mt-7 overflow-x-auto rounded-xl border border-[var(--line)]">
        <table className="w-full min-w-[480px] text-left text-[13px]">
          <thead className="bg-[var(--hover)] font-mono text-[10px] uppercase tracking-[0.12em] text-[var(--muted)]">
            <tr>
              <th className="px-4 py-2.5 font-normal">Metric</th>
              <th className="px-4 py-2.5 font-normal">Window I</th>
              <th className="px-4 py-2.5 font-normal">Window II</th>
              <th className="px-4 py-2.5 text-right font-normal">Change</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--line)]">
            {[
              {
                m: "KL divergence",
                a: data.normal_window.kl_score.toFixed(4),
                b: data.drifted_window.kl_score.toFixed(4),
                delta: data.normal_window.kl_score > 0 ? `×${(data.drifted_window.kl_score / data.normal_window.kl_score).toFixed(1)}` : "–",
                bad: data.drifted_window.kl_score > data.normal_window.kl_score,
              },
              {
                m: "Fraud recall",
                a: `${(data.normal_window.fraud_recall * 100).toFixed(1)}%`,
                b: `${(data.drifted_window.fraud_recall * 100).toFixed(1)}%`,
                delta: `${((data.drifted_window.fraud_recall - data.normal_window.fraud_recall) * 100).toFixed(1)} pp`,
                bad: data.drifted_window.fraud_recall < data.normal_window.fraud_recall,
              },
              {
                m: "Status",
                a: data.normal_window.drift_detected ? "Drift" : "Stable",
                b: data.drifted_window.drift_detected ? "Drift" : "Stable",
                delta: "",
                bad: false,
                status: true,
              },
              {
                m: "Top feature",
                a: topFeature(data.normal_window),
                b: topFeature(data.drifted_window),
                delta: "",
                bad: false,
                mono: true,
              },
            ].map((row) => (
              <tr key={row.m} className="transition hover:bg-[var(--hover)]">
                <td className="px-4 py-2.5 text-[var(--muted)]">{row.m}</td>
                {[row.a, row.b].map((v, j) => (
                  <td key={j} className={`px-4 py-2.5 ${row.mono || !row.status ? "font-mono" : ""}`}>
                    {row.status ? (
                      <span className={`rounded-md px-1.5 py-0.5 font-mono text-[11px] ${v === "Drift" ? TONE_BG.fraud : TONE_BG.safe}`}>{v}</span>
                    ) : (
                      v
                    )}
                  </td>
                ))}
                <td className={`px-4 py-2.5 text-right font-mono ${row.bad ? "text-[var(--fraud)]" : "text-[var(--muted)]"}`}>{row.delta}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}

/* ────────────────────────────────────────────────────────────
   Feature table
   ──────────────────────────────────────────────────────────── */
function featureMeta(word: string): { channel: string; icon: ReactNode } {
  const w = word.toLowerCase();
  if (w.endsWith("_net")) return { channel: "Online", icon: <Globe className="h-3.5 w-3.5" /> };
  if (w.endsWith("_pos")) return { channel: "In-person", icon: <Store className="h-3.5 w-3.5" /> };
  if (w.includes("night") || w.includes("hour") || w.includes("time")) return { channel: "Time", icon: <Moon className="h-3.5 w-3.5" /> };
  if (w.includes("amt") || w.includes("amount")) return { channel: "Amount", icon: <Banknote className="h-3.5 w-3.5" /> };
  if (w.includes("gas") || w.includes("transport")) return { channel: "Transport", icon: <Fuel className="h-3.5 w-3.5" /> };
  return { channel: "Category", icon: <Tag className="h-3.5 w-3.5" /> };
}

function severityFor(strength: number): Tone {
  return strength > 0.6 ? "fraud" : strength > 0.3 ? "warn" : "safe";
}

function FeatureTable({ keywords }: { keywords: [string, number][] }) {
  const max = useMemo(() => Math.max(0.0001, ...keywords.map(([, s]) => s)), [keywords]);
  const total = useMemo(() => keywords.reduce((a, [, s]) => a + s, 0), [keywords]);

  return (
    <Panel
      title="Feature drift"
      description="Terms ranked by their contribution to the shifted window's KL divergence"
      icon={<ListOrdered className="h-4 w-4" />}
      action={<span className="whitespace-nowrap rounded-md border border-[var(--line)] px-2 py-1 font-mono text-[11px] text-[var(--muted)]">{keywords.length} terms</span>}
      bodyClassName="p-0"
    >
      {keywords.length === 0 ? (
        <p className="p-6 text-sm text-[var(--muted)]">No drifting terms in this window.</p>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full min-w-[560px] text-left text-[13px]">
            <thead className="font-mono text-[10px] uppercase tracking-[0.12em] text-[var(--muted)]">
              <tr className="border-b border-[var(--line)]">
                <th className="py-3 pl-5 pr-2 font-normal">#</th>
                <th className="px-2 py-3 font-normal">Feature</th>
                <th className="px-2 py-3 font-normal">Channel</th>
                <th className="w-[38%] px-2 py-3 font-normal">KL contribution</th>
                <th className="px-2 py-3 text-right font-normal">Share</th>
                <th className="py-3 pl-2 pr-5 text-right font-normal">Value</th>
              </tr>
            </thead>
            <tbody>
              {keywords.map(([word, score], i) => {
                const strength = score / max;
                const sev = severityFor(strength);
                const meta = featureMeta(word);
                return (
                  <motion.tr
                    key={word}
                    initial={{ opacity: 0, x: -6 }}
                    animate={{ opacity: 1, x: 0 }}
                    transition={{ delay: 0.25 + i * 0.05, duration: 0.4, ease: EASE }}
                    className="border-b border-[var(--line)] transition last:border-0 hover:bg-[var(--hover)]"
                  >
                    <td className="py-3 pl-5 pr-2 font-mono text-[11px] text-[var(--muted)]">{String(i + 1).padStart(2, "0")}</td>
                    <td className="px-2 py-3">
                      <span className="flex items-center gap-2 font-mono">
                        <span className={`h-1.5 w-1.5 rounded-full ${sev === "fraud" ? "bg-[var(--fraud)] glow-fraud" : sev === "warn" ? "bg-[var(--warn)]" : "bg-[var(--safe)]"}`} />
                        {word}
                      </span>
                    </td>
                    <td className="px-2 py-3">
                      <span className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-md border border-[var(--line)] px-2 py-0.5 text-[12px] text-[var(--muted)]">
                        {meta.icon}
                        {meta.channel}
                      </span>
                    </td>
                    <td className="px-2 py-3">
                      <div className="h-1.5 overflow-hidden rounded-full bg-[var(--track)]">
                        <motion.div
                          className={`relative h-full rounded-full ${sev === "fraud" ? "bar-fraud" : sev === "warn" ? "bg-[var(--warn)]" : "bg-[var(--safe)]"}`}
                          initial={{ width: 0 }}
                          animate={{ width: `${strength * 100}%` }}
                          transition={{ delay: 0.3 + i * 0.05, duration: 0.9, ease: EASE }}
                        />
                      </div>
                    </td>
                    <td className="px-2 py-3 text-right font-mono tabular-nums">{total > 0 ? ((score / total) * 100).toFixed(0) : 0}%</td>
                    <td className="py-3 pl-2 pr-5 text-right font-mono tabular-nums text-[var(--muted)]">{score.toFixed(4)}</td>
                  </motion.tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  );
}

/* ────────────────────────────────────────────────────────────
   Threshold + activity
   ──────────────────────────────────────────────────────────── */
function ThresholdPanel({ value, onChange, kl }: { value: number; onChange: (v: number) => void; kl: number }) {
  const pct = ((value - MIN_T) / (MAX_T - MIN_T)) * 100;
  const klPct = Math.min(100, Math.max(0, ((kl - MIN_T) / (MAX_T - MIN_T)) * 100));
  return (
    <Panel
      title="Alert threshold"
      description="KL above this raises a drift alert"
      icon={<SlidersHorizontal className="h-4 w-4" />}
      action={
        <motion.span
          key={value.toFixed(3)}
          initial={{ y: -4, opacity: 0 }}
          animate={{ y: 0, opacity: 1 }}
          className="rounded-md border border-[var(--line)] bg-[var(--hover)] px-2 py-1 font-mono text-xs tabular-nums"
        >
          {value.toFixed(3)}
        </motion.span>
      }
    >
      <div className="relative pt-5">
        {/* marker for current shifted KL */}
        <div className="pointer-events-none absolute top-0 -translate-x-1/2 font-mono text-[10px] text-[var(--fraud)]" style={{ left: `${klPct}%` }}>
          ▼ KL
        </div>
        <input
          type="range"
          min={MIN_T}
          max={MAX_T}
          step={0.005}
          value={value}
          onChange={(e) => onChange(parseFloat(e.target.value))}
          aria-label="KL alert threshold"
          className="dash-range w-full"
          style={{ background: `linear-gradient(90deg, var(--safe) 0%, var(--safe) ${pct}%, var(--track) ${pct}%)` }}
        />
      </div>
      <div className="mt-4 grid grid-cols-4 gap-1 rounded-lg border border-[var(--line)] bg-[var(--hover)] p-1">
        {PRESETS.map((p) => {
          const active = Math.abs(p - value) < 1e-6;
          return (
            <button
              key={p}
              onClick={() => onChange(p)}
              className={`relative rounded-md py-1.5 font-mono text-xs transition ${active ? "text-[var(--ink)]" : "text-[var(--muted)] hover:text-[var(--ink)]"}`}
            >
              {active && (
                <motion.span
                  layoutId="preset-pill"
                  className="absolute inset-0 rounded-md border border-[var(--line-strong)] bg-[var(--card)] shadow-sm"
                  transition={{ type: "spring", stiffness: 420, damping: 34 }}
                />
              )}
              <span className="relative">{p.toFixed(2)}</span>
            </button>
          );
        })}
      </div>
    </Panel>
  );
}

function ActivityPanel({ log }: { log: LogEntry[] }) {
  const tone: Record<LogKind, string> = {
    ok: "bg-[var(--safe)]",
    alert: "bg-[var(--fraud)]",
    info: "bg-[var(--warn)]",
    report: "bg-[var(--ai)]",
  };
  return (
    <Panel title="Event log" description="This session" icon={<Activity className="h-4 w-4" />} className="flex-1" bodyClassName="px-5 py-3">
      {log.length === 0 ? (
        <p className="py-3 text-[13px] text-[var(--muted)]">No events yet.</p>
      ) : (
        <ul className="relative">
          <span className="absolute bottom-2 left-[3px] top-2 w-px bg-[var(--line)]" />
          <AnimatePresence initial={false}>
            {log.map((e) => (
              <motion.li
                key={e.id}
                layout
                initial={{ opacity: 0, x: -6 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.35, ease: EASE }}
                className="relative flex gap-3 py-1.5 pl-4"
              >
                <span className={`absolute left-0 top-[10px] h-[7px] w-[7px] rounded-full ${tone[e.kind]}`} />
                <span className="flex-1 text-[13px] leading-snug">{e.text}</span>
                <span className="shrink-0 font-mono text-[11px] text-[var(--muted)]">{formatTime(e.at)}</span>
              </motion.li>
            ))}
          </AnimatePresence>
        </ul>
      )}
    </Panel>
  );
}

/* ────────────────────────────────────────────────────────────
   Incident report
   ──────────────────────────────────────────────────────────── */
function IncidentPanel({
  data,
  severity,
  explanation,
  reportThreshold,
  reportAt,
  currentThreshold,
  error,
  analyzing,
  isDemo,
  canGenerate,
  onGenerate,
}: {
  data: EvaluationData;
  severity: Severity;
  explanation: string;
  reportThreshold: number | null;
  reportAt: Date | null;
  currentThreshold: number;
  error: string | null;
  analyzing: boolean;
  isDemo: boolean;
  canGenerate: boolean;
  onGenerate: () => void;
}) {
  const [tab, setTab] = useState<"report" | "raw">("report");
  const [copied, setCopied] = useState(false);
  const raw = useMemo(() => JSON.stringify(data, null, 2), [data]);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(tab === "raw" ? raw : explanation);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      /* clipboard unavailable */
    }
  };

  return (
    <Panel
      title="Incident report"
      description="Root-cause analysis written by Claude from the current drift metrics"
      icon={<FileWarning className="h-4 w-4" />}
      bodyClassName="p-0"
      action={
        <button
          onClick={onGenerate}
          disabled={!canGenerate}
          className="ai-btn inline-flex h-8 items-center gap-2 rounded-lg px-3 text-[13px] font-medium text-white transition disabled:cursor-not-allowed disabled:opacity-40"
        >
          {analyzing ? <RefreshCw className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
          {analyzing ? "Analyzing" : explanation ? "Regenerate" : "Generate"}
        </button>
      }
    >
      <div className="grid lg:grid-cols-[1fr_280px]">
        <div className="min-w-0 border-[var(--line)] lg:border-r">
          {/* tabs */}
          <div className="flex items-center justify-between border-b border-[var(--line)] px-5">
            <div className="flex gap-5">
              {(["report", "raw"] as const).map((t) => (
                <button
                  key={t}
                  onClick={() => setTab(t)}
                  className={`relative py-3 text-[13px] font-medium transition ${tab === t ? "text-[var(--ink)]" : "text-[var(--muted)] hover:text-[var(--ink)]"}`}
                >
                  {t === "report" ? "Report" : "Raw metrics"}
                  {tab === t && <motion.span layoutId="incident-tab" className="absolute inset-x-0 -bottom-px h-[2px] rounded-full bg-[var(--ai)]" />}
                </button>
              ))}
            </div>
            {(tab === "raw" || explanation) && (
              <button
                onClick={copy}
                className="inline-flex items-center gap-1.5 rounded-md px-2 py-1 text-xs text-[var(--muted)] transition hover:bg-[var(--hover)] hover:text-[var(--ink)]"
              >
                {copied ? <Check className="h-3.5 w-3.5 text-[var(--safe)]" /> : <Copy className="h-3.5 w-3.5" />}
                {copied ? "Copied" : "Copy"}
              </button>
            )}
          </div>

          <div className="min-h-[320px] p-5">
            <AnimatePresence mode="wait">
              {tab === "raw" ? (
                <motion.pre
                  key="raw"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  className="max-h-[420px] overflow-auto rounded-xl border border-[var(--line)] bg-[var(--code)] p-4 font-mono text-[12px] leading-relaxed text-[var(--code-ink)]"
                >
                  {raw}
                </motion.pre>
              ) : analyzing ? (
                <motion.div key="loading" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="space-y-3">
                  {[30, 94, 88, 70, 26, 92, 84, 58].map((w, i) => (
                    <div key={i} className={`shimmer rounded ${i === 0 || i === 4 ? "h-4" : "h-3"}`} style={{ width: `${w}%` }} />
                  ))}
                  <p className="pt-2 font-mono text-[11px] uppercase tracking-[0.14em] text-[var(--ai)]">Analyzing drift signature…</p>
                </motion.div>
              ) : explanation ? (
                <motion.div key="report" initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: 0.4, ease: EASE }}>
                  {reportThreshold !== null && reportThreshold !== currentThreshold && (
                    <p className="mb-4 rounded-lg border border-[var(--warn-line)] bg-[var(--warn-soft)] px-3 py-2 text-xs text-[var(--warn)]">
                      The threshold has changed since this report was generated.
                    </p>
                  )}
                  <ReportBody text={explanation} />
                </motion.div>
              ) : (
                <motion.div key="empty" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="flex min-h-[280px] flex-col items-center justify-center text-center">
                  <div className="relative mb-4 grid h-14 w-14 place-items-center rounded-2xl border border-[var(--line)] bg-[var(--hover)]">
                    <span className="absolute inset-0 rounded-2xl bg-[var(--ai)] opacity-20 blur-xl" />
                    <Sparkles className="relative h-6 w-6 text-[var(--ai)]" />
                  </div>
                  <p className="text-sm font-medium">{error ? "Report failed" : "No report yet"}</p>
                  <p className="mt-1 max-w-sm text-[13px] text-[var(--muted)]">
                    {error
                      ? error
                      : data.drifted_window.drift_detected
                      ? "Drift is active. Generate a report and Claude will explain what changed and what to do next."
                      : "Reports are available once the shifted window crosses the threshold."}
                  </p>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </div>

        {/* incident metadata */}
        <dl className="grid grid-cols-2 gap-px bg-[var(--line)] text-[13px] lg:grid-cols-1 lg:content-start lg:bg-transparent">
          {[
            ["Severity", <SevText key="s" severity={severity} />],
            ["Status", explanation ? "Report ready" : analyzing ? "Analyzing" : data.drifted_window.drift_detected ? "Open" : "No incident"],
            ["Threshold", <span key="t" className="font-mono">{(reportThreshold ?? currentThreshold).toFixed(3)}</span>],
            ["Shifted KL", <span key="k" className="font-mono">{data.drifted_window.kl_score.toFixed(4)}</span>],
            ["Generated", reportAt ? <span key="g" className="font-mono">{formatTime(reportAt)}</span> : "–"],
            ["Source", isDemo ? "Sample data" : "FastAPI backend"],
          ].map(([k, v]) => (
            <div key={k as string} className="bg-[var(--panel-solid)] px-5 py-3 lg:border-b lg:border-[var(--line)]">
              <dt className="font-mono text-[10px] uppercase tracking-[0.12em] text-[var(--muted)]">{k}</dt>
              <dd className="mt-1">{v}</dd>
            </div>
          ))}
        </dl>
      </div>
    </Panel>
  );
}

function SevText({ severity }: { severity: Severity }) {
  const map: Record<Severity, [string, string]> = {
    none: ["None", "text-[var(--safe)]"],
    low: ["Low", "text-[var(--warn)]"],
    medium: ["Medium", "text-[#FF8A5C]"],
    high: ["High", "text-[var(--fraud)]"],
  };
  const [label, cls] = map[severity];
  return <span className={`font-medium ${cls}`}>{label}</span>;
}

function renderInline(s: string): ReactNode[] {
  return s.split(/(\*\*[^*]+\*\*)/g).map((part, i) =>
    part.startsWith("**") && part.endsWith("**") ? (
      <code key={i} className="rounded bg-[var(--hover)] px-1 py-0.5 font-mono text-[0.9em] text-[var(--ink)]">
        {part.slice(2, -2)}
      </code>
    ) : (
      part
    )
  );
}

function ReportBody({ text }: { text: string }) {
  const out: ReactNode[] = [];
  let bullets: string[] = [];
  let para: string[] = [];

  const flushBullets = () => {
    if (!bullets.length) return;
    const items = bullets;
    out.push(
      <ul key={`ul-${out.length}`} className="space-y-1.5">
        {items.map((b, j) => (
          <li key={j} className="flex gap-2.5">
            <span className="mt-[0.55rem] h-1 w-1 shrink-0 rounded-full bg-[var(--ai)]" />
            <span>{renderInline(b)}</span>
          </li>
        ))}
      </ul>
    );
    bullets = [];
  };
  const flushPara = () => {
    if (!para.length) return;
    out.push(<p key={`p-${out.length}`}>{renderInline(para.join(" "))}</p>);
    para = [];
  };

  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (!line) {
      flushBullets();
      flushPara();
    } else if (/^#{1,4}\s/.test(line)) {
      flushBullets();
      flushPara();
      out.push(
        <h4 key={`h-${out.length}`} className="pt-2 font-mono text-[11px] uppercase tracking-[0.14em] text-[var(--muted)] first:pt-0">
          {line.replace(/^#{1,4}\s/, "")}
        </h4>
      );
    } else if (/^([-*•]|\d+\.)\s/.test(line)) {
      flushPara();
      bullets.push(line.replace(/^([-*•]|\d+\.)\s/, ""));
    } else {
      flushBullets();
      para.push(line);
    }
  }
  flushBullets();
  flushPara();

  return <div className="space-y-3 text-[14px] leading-relaxed text-[var(--ink-soft)]">{out}</div>;
}

/* ────────────────────────────────────────────────────────────
   Small pieces
   ──────────────────────────────────────────────────────────── */
function AnimatedNumber({ value, decimals = 2 }: { value: number; decimals?: number }) {
  const [display, setDisplay] = useState(0);
  const current = useRef(0);
  useEffect(() => {
    const controls = animate(current.current, value, {
      duration: 0.9,
      ease: EASE,
      onUpdate: (v) => {
        current.current = v;
        setDisplay(v);
      },
    });
    return () => controls.stop();
  }, [value]);
  return <>{display.toFixed(decimals)}</>;
}

function LogoMark() {
  return (
    <span className="relative grid h-9 w-9 place-items-center rounded-xl border border-[var(--line-strong)] bg-[var(--card)]">
      <span className="absolute inset-0 rounded-xl bg-[var(--fraud)] opacity-15 blur-md" />
      <svg viewBox="0 0 24 24" className="relative h-5 w-5" fill="none" aria-hidden>
        <path d="M12 2.5 4 5.5v6c0 4.6 3.3 8.6 8 10 4.7-1.4 8-5.4 8-10v-6l-8-3Z" stroke="var(--ink)" strokeWidth="1.5" strokeLinejoin="round" />
        <path d="M7.5 12.5h2.2l1.3-3 2 5.5 1.3-2.5h2.2" stroke="var(--fraud)" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    </span>
  );
}

function StatusDot({ state }: { state: "ok" | "busy" | "warn" }) {
  const color = state === "ok" ? "bg-[var(--safe)]" : state === "busy" ? "bg-[var(--ai)]" : "bg-[var(--warn)]";
  return (
    <span className="relative flex h-2 w-2 shrink-0">
      {state !== "warn" && <span className={`absolute inline-flex h-full w-full animate-ping rounded-full opacity-60 ${color}`} />}
      <span className={`relative inline-flex h-2 w-2 rounded-full ${color}`} />
    </span>
  );
}

function formatTime(d: Date) {
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function SkeletonDashboard() {
  return (
    <div className="space-y-4" aria-busy="true" aria-label="Loading drift metrics">
      <div className="shimmer h-[240px] rounded-2xl" />
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {Array.from({ length: 4 }).map((_, i) => (
          <div key={i} className="shimmer h-[160px] rounded-2xl" />
        ))}
      </div>
      <div className="grid gap-4 xl:grid-cols-3">
        <div className="shimmer h-[380px] rounded-2xl xl:col-span-2" />
        <div className="shimmer h-[380px] rounded-2xl" />
      </div>
    </div>
  );
}

/* ────────────────────────────────────────────────────────────
   Canvas helpers
   ──────────────────────────────────────────────────────────── */
function hashString(s: string) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function mulberry32(a: number) {
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Sizes a canvas to its box, runs draw() each frame while visible, stops for reduced motion. */
function useCanvasLoop(
  ref: RefObject<HTMLCanvasElement | null>,
  draw: (ctx: CanvasRenderingContext2D, w: number, h: number, now: number) => void,
  deps: unknown[]
) {
  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    let w = 0;
    let h = 0;
    let raf = 0;
    let visible = true;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    const frame = (now: number) => {
      if (!w || !h) return;
      ctx.setTransform(Math.min(2, window.devicePixelRatio || 1), 0, 0, Math.min(2, window.devicePixelRatio || 1), 0, 0);
      draw(ctx, w, h, now);
    };
    const resize = () => {
      const r = canvas.getBoundingClientRect();
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      w = r.width;
      h = r.height;
      canvas.width = Math.max(1, Math.round(w * dpr));
      canvas.height = Math.max(1, Math.round(h * dpr));
      frame(performance.now());
    };
    const loop = (now: number) => {
      if (visible) frame(now);
      raf = requestAnimationFrame(loop);
    };
    const ro = new ResizeObserver(resize);
    ro.observe(canvas);
    const io = new IntersectionObserver(([e]) => {
      visible = e.isIntersecting;
    });
    io.observe(canvas);
    resize();
    if (!reduce) raf = requestAnimationFrame(loop);
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      io.disconnect();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
}

/* ────────────────────────────────────────────────────────────
   TransactionStream: transactions flowing through lanes, a scanner
   sweeping across, flagged ones glowing red (share = fraudRatio),
   and baseline vs live distribution curves pulled apart by `shift`.
   ──────────────────────────────────────────────────────────── */
function TransactionStream({ fraudRatio, shift }: { fraudRatio: number; shift: number }) {
  const ref = useRef<HTMLCanvasElement>(null);

  const parts = useMemo(() => {
    const rand = mulberry32(hashString("stream"));
    return Array.from({ length: 140 }, () => ({
      lane: Math.floor(rand() * 9),
      x: rand(),
      speed: 0.00004 + rand() * 0.00009,
      len: 10 + rand() * 34,
      flagged: rand() < fraudRatio,
      wobble: rand() * Math.PI * 2,
    }));
  }, [fraudRatio]);

  useCanvasLoop(
    ref,
    (ctx, w, h, now) => {
      // background
      const bg = ctx.createLinearGradient(0, 0, w, h);
      bg.addColorStop(0, "#060A12");
      bg.addColorStop(1, "#0B1220");
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);

      // grid
      ctx.strokeStyle = "rgba(120,160,220,0.06)";
      ctx.lineWidth = 1;
      for (let x = 0; x < w; x += 32) {
        ctx.beginPath();
        ctx.moveTo(x + 0.5, 0);
        ctx.lineTo(x + 0.5, h);
        ctx.stroke();
      }
      for (let y = 0; y < h; y += 32) {
        ctx.beginPath();
        ctx.moveTo(0, y + 0.5);
        ctx.lineTo(w, y + 0.5);
        ctx.stroke();
      }

      // distribution curves (baseline vs live)
      const base = h - 8;
      const amp = h * 0.42;
      const sigma = w * 0.09;
      const mu1 = w * 0.55;
      const mu2 = mu1 + shift * w * 0.22;
      const curve = (mu: number, color: string, fill: string) => {
        ctx.beginPath();
        ctx.moveTo(w * 0.3, base);
        for (let x = w * 0.3; x <= w; x += 4) {
          const y = base - amp * Math.exp(-((x - mu) ** 2) / (2 * sigma * sigma));
          ctx.lineTo(x, y);
        }
        ctx.lineTo(w, base);
        ctx.closePath();
        const g = ctx.createLinearGradient(0, base - amp, 0, base);
        g.addColorStop(0, fill);
        g.addColorStop(1, "rgba(0,0,0,0)");
        ctx.fillStyle = g;
        ctx.fill();
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.5;
        ctx.stroke();
      };
      curve(mu1, "rgba(61,224,192,0.55)", "rgba(61,224,192,0.14)");
      curve(mu2, "rgba(255,107,122,0.65)", "rgba(255,107,122,0.14)");

      // lanes + transactions
      const lanes = 9;
      const laneH = (h * 0.78) / lanes;
      const scanX = ((now * 0.00009) % 1.2) * w - w * 0.1;
      for (const p of parts) {
        const x = ((p.x + now * p.speed) % 1.15) * w - w * 0.08;
        const y = h * 0.08 + p.lane * laneH + laneH / 2 + Math.sin(now * 0.001 + p.wobble) * 2;
        const color = p.flagged ? "255,107,122" : "110,180,255";
        const g = ctx.createLinearGradient(x - p.len, 0, x, 0);
        g.addColorStop(0, `rgba(${color},0)`);
        g.addColorStop(1, `rgba(${color},${p.flagged ? 0.95 : 0.5})`);
        ctx.fillStyle = g;
        ctx.fillRect(x - p.len, y - 1, p.len, 2);
        ctx.beginPath();
        ctx.arc(x, y, p.flagged ? 2.4 : 1.6, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(${color},1)`;
        if (p.flagged) {
          ctx.shadowColor = "rgba(255,107,122,0.9)";
          ctx.shadowBlur = 12;
        }
        ctx.fill();
        ctx.shadowBlur = 0;

        // scanner lock-on bracket
        if (p.flagged && Math.abs(x - scanX) < 40) {
          const a = 1 - Math.abs(x - scanX) / 40;
          ctx.strokeStyle = `rgba(255,107,122,${a})`;
          ctx.lineWidth = 1;
          const s = 7;
          ctx.strokeRect(x - s, y - s, s * 2, s * 2);
        }
      }

      // scanner line
      const sg = ctx.createLinearGradient(scanX - 60, 0, scanX, 0);
      sg.addColorStop(0, "rgba(61,224,192,0)");
      sg.addColorStop(1, "rgba(61,224,192,0.10)");
      ctx.fillStyle = sg;
      ctx.fillRect(scanX - 60, 0, 60, h);
      ctx.fillStyle = "rgba(61,224,192,0.6)";
      ctx.fillRect(scanX, 0, 1, h);
    },
    [parts, shift]
  );

  return <canvas ref={ref} className="block h-full w-full" aria-hidden />;
}

/* ────────────────────────────────────────────────────────────
   DriftRadar: rotating sweep, one blip per drifting feature.
   Distance from centre = KL contribution; blips flare as the sweep passes.
   ──────────────────────────────────────────────────────────── */
function DriftRadar({ keywords, dark }: { keywords: [string, number][]; dark: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);

  const blips = useMemo(() => {
    const max = Math.max(0.0001, ...keywords.map(([, s]) => s));
    return keywords.map(([word, score], i) => {
      const strength = score / max;
      return {
        word,
        strength,
        angle: ((hashString(word) % 360) * Math.PI) / 180 + i * 0.35,
        r: 0.22 + 0.68 * strength,
        color: strength > 0.6 ? [255, 107, 122] : strength > 0.3 ? [245, 181, 68] : [61, 224, 192],
      };
    });
  }, [keywords]);

  useCanvasLoop(
    ref,
    (ctx, w, h, now) => {
      ctx.clearRect(0, 0, w, h);
      const cx = w / 2;
      const cy = h / 2;
      const R = Math.min(w, h) / 2 - 14;
      const line = dark ? "rgba(150,180,220,0.14)" : "rgba(30,40,60,0.14)";
      const label = dark ? "rgba(220,230,245,0.85)" : "rgba(20,28,40,0.85)";

      // backdrop
      const bg = ctx.createRadialGradient(cx, cy, 0, cx, cy, R);
      bg.addColorStop(0, dark ? "rgba(61,224,192,0.06)" : "rgba(20,160,140,0.06)");
      bg.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = bg;
      ctx.beginPath();
      ctx.arc(cx, cy, R, 0, Math.PI * 2);
      ctx.fill();

      // rings + crosshair
      ctx.strokeStyle = line;
      ctx.lineWidth = 1;
      for (let k = 1; k <= 4; k++) {
        ctx.beginPath();
        ctx.arc(cx, cy, (R * k) / 4, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.beginPath();
      ctx.moveTo(cx - R, cy);
      ctx.lineTo(cx + R, cy);
      ctx.moveTo(cx, cy - R);
      ctx.lineTo(cx, cy + R);
      ctx.stroke();
      for (let a = 0; a < 360; a += 10) {
        const t = (a * Math.PI) / 180;
        const len = a % 30 === 0 ? 7 : 3;
        ctx.beginPath();
        ctx.moveTo(cx + Math.cos(t) * R, cy + Math.sin(t) * R);
        ctx.lineTo(cx + Math.cos(t) * (R - len), cy + Math.sin(t) * (R - len));
        ctx.stroke();
      }

      // sweep (drawn as thin fading wedges for broad browser support)
      const sweep = (now * 0.0012) % (Math.PI * 2);
      const slices = 28;
      const span = Math.PI * 0.55;
      for (let i = 0; i < slices; i++) {
        const a1 = sweep - (span * (i + 1)) / slices;
        const a2 = sweep - (span * i) / slices;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.arc(cx, cy, R, a1, a2);
        ctx.closePath();
        ctx.fillStyle = `rgba(61,224,192,${0.16 * (1 - i / slices) ** 2})`;
        ctx.fill();
      }
      ctx.strokeStyle = "rgba(61,224,192,0.8)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + Math.cos(sweep) * R, cy + Math.sin(sweep) * R);
      ctx.stroke();

      // blips
      ctx.font = "500 10px 'Geist Mono', ui-monospace, monospace";
      for (const b of blips) {
        const bx = cx + Math.cos(b.angle) * b.r * R;
        const by = cy + Math.sin(b.angle) * b.r * R;
        let since = sweep - ((b.angle % (Math.PI * 2)) + Math.PI * 2) % (Math.PI * 2);
        since = ((since % (Math.PI * 2)) + Math.PI * 2) % (Math.PI * 2);
        const flare = Math.max(0, 1 - since / 1.8);
        const [r, g, bl] = b.color;
        const size = 2.5 + b.strength * 3.5;

        if (since < 1.2) {
          ctx.strokeStyle = `rgba(${r},${g},${bl},${0.6 * (1 - since / 1.2)})`;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.arc(bx, by, size + since * 14, 0, Math.PI * 2);
          ctx.stroke();
        }
        ctx.shadowColor = `rgba(${r},${g},${bl},0.9)`;
        ctx.shadowBlur = 6 + flare * 14;
        ctx.fillStyle = `rgba(${r},${g},${bl},${0.55 + 0.45 * flare})`;
        ctx.beginPath();
        ctx.arc(bx, by, size, 0, Math.PI * 2);
        ctx.fill();
        ctx.shadowBlur = 0;

        ctx.fillStyle = label;
        ctx.globalAlpha = 0.55 + 0.45 * flare;
        const tw = ctx.measureText(b.word).width;
        let right = Math.cos(b.angle) >= 0;
        if (right && bx + size + 6 + tw > w - 2) right = false;
        if (!right && bx - size - 6 - tw < 2) right = true;
        ctx.textAlign = right ? "left" : "right";
        ctx.fillText(b.word, bx + (right ? size + 6 : -size - 6), by + 3);
        ctx.globalAlpha = 1;
      }

      // centre
      ctx.fillStyle = "rgba(61,224,192,0.9)";
      ctx.beginPath();
      ctx.arc(cx, cy, 2.5, 0, Math.PI * 2);
      ctx.fill();
    },
    [blips, dark]
  );

  return <canvas ref={ref} className="absolute inset-0 block h-full w-full" aria-label="Radar of drifting features" role="img" />;
}

/* ────────────────────────────────────────────────────────────
   Global styles + theme tokens
   ──────────────────────────────────────────────────────────── */
function GlobalStyles() {
  return (
    <style>{`
      @import url('https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600;700&family=Geist+Mono:wght@400;500&display=swap');

      .theme-dark {
        --bg: #05070B; --panel: #0A0E15; --panel-solid: #0A0E15; --card: #0F141D; --hover: rgba(255,255,255,0.035);
        --line: rgba(255,255,255,0.07); --line-strong: rgba(255,255,255,0.14);
        --ink: #E8ECF4; --ink-soft: #B7C0CF; --muted: #7A8597;
        --track: rgba(255,255,255,0.06); --muted-bar: #4B5566;
        --fraud: #FF6B7A; --fraud-soft: rgba(255,107,122,0.12);
        --safe: #3DE0C0; --safe-soft: rgba(61,224,192,0.10);
        --warn: #F5B544; --warn-soft: rgba(245,181,68,0.10); --warn-line: rgba(245,181,68,0.25);
        --ai: #9B8CFF; --ai-soft: rgba(155,140,255,0.12);
        --code: #04060A; --code-ink: #B9C6DA;
        --dot: rgba(255,255,255,0.05);
      }
      .theme-light {
        --bg: #F4F6FA; --panel: #FFFFFF; --panel-solid: #FFFFFF; --card: #FFFFFF; --hover: rgba(15,23,42,0.035);
        --line: rgba(15,23,42,0.08); --line-strong: rgba(15,23,42,0.16);
        --ink: #0D1321; --ink-soft: #3A4558; --muted: #677387;
        --track: rgba(15,23,42,0.07); --muted-bar: #A3ADBD;
        --fraud: #E5354B; --fraud-soft: rgba(229,53,75,0.09);
        --safe: #0E9F87; --safe-soft: rgba(14,159,135,0.09);
        --warn: #C47F0E; --warn-soft: rgba(196,127,14,0.08); --warn-line: rgba(196,127,14,0.25);
        --ai: #6B5BEF; --ai-soft: rgba(107,91,239,0.09);
        --code: #0B1220; --code-ink: #B9C6DA;
        --dot: rgba(15,23,42,0.06);
      }

      .font-sans { font-family: 'Geist', ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif; }
      .font-mono { font-family: 'Geist Mono', ui-monospace, SFMono-Regular, Menlo, monospace; }

      .dot-grid {
        background-image: radial-gradient(var(--dot) 1px, transparent 1px);
        background-size: 22px 22px;
        mask-image: radial-gradient(ellipse at 50% 0%, #000 30%, transparent 80%);
        -webkit-mask-image: radial-gradient(ellipse at 50% 0%, #000 30%, transparent 80%);
      }

      .frosted {
        background: color-mix(in srgb, var(--bg) 78%, transparent);
        backdrop-filter: blur(18px) saturate(140%); -webkit-backdrop-filter: blur(18px) saturate(140%);
      }
      .panel {
        background: var(--panel);
        border: 1px solid var(--line);
        box-shadow: inset 0 1px 0 rgba(255,255,255,0.03);
      }
      .theme-light .panel { box-shadow: 0 1px 2px rgba(15,23,42,0.04); }

      .kpi { transition: border-color .3s ease, transform .3s ease; }
      .kpi:hover { transform: translateY(-2px); border-color: var(--line-strong); }
      .kpi::before {
        content: ""; position: absolute; inset: 0; pointer-events: none; opacity: .0; transition: opacity .3s ease;
        background: radial-gradient(120% 80% at 100% 0%, var(--glow, transparent), transparent 60%);
      }
      .kpi:hover::before { opacity: 1; }
      .kpi-fraud { --glow: rgba(255,107,122,0.10); }
      .kpi-safe  { --glow: rgba(61,224,192,0.08); }
      .kpi-warn  { --glow: rgba(245,181,68,0.08); }
      .kpi-fraud::after {
        content: ""; position: absolute; left: 0; right: 0; top: 0; height: 1px;
        background: linear-gradient(90deg, transparent, var(--fraud), transparent); opacity: .7;
      }

      .glow-fraud { box-shadow: 0 0 10px var(--fraud); }

      .bar-safe { background: linear-gradient(90deg, color-mix(in srgb, var(--safe) 55%, transparent), var(--safe)); }
      .bar-fraud { overflow: hidden; background: linear-gradient(90deg, color-mix(in srgb, var(--fraud) 55%, transparent), var(--fraud)); box-shadow: 0 0 16px color-mix(in srgb, var(--fraud) 45%, transparent); }
      .bar-fraud::after {
        content: ""; position: absolute; inset: 0;
        background: linear-gradient(90deg, transparent 0%, rgba(255,255,255,0.35) 50%, transparent 100%);
        transform: translateX(-100%); animation: scan 2.4s ease-in-out infinite;
      }
      @keyframes scan { to { transform: translateX(100%); } }

      .ai-btn {
        background: linear-gradient(135deg, #8B7CFF 0%, #6B5BEF 100%);
        box-shadow: 0 0 0 1px rgba(255,255,255,0.08) inset, 0 6px 20px -6px rgba(107,91,239,0.7);
      }
      .ai-btn:not(:disabled):hover { filter: brightness(1.08); }

      .shimmer {
        background: linear-gradient(90deg, var(--hover) 0%, var(--line-strong) 50%, var(--hover) 100%);
        background-size: 200% 100%;
        animation: shimmer 1.4s ease-in-out infinite;
      }
      @keyframes shimmer { 0% { background-position: 200% 0; } 100% { background-position: -200% 0; } }

      .dash-range { -webkit-appearance: none; appearance: none; height: 4px; border-radius: 999px; outline: none; cursor: pointer; }
      .dash-range::-webkit-slider-thumb {
        -webkit-appearance: none; width: 16px; height: 16px; border-radius: 50%;
        background: var(--ink); border: 3px solid var(--panel-solid);
        box-shadow: 0 0 0 1px var(--line-strong), 0 0 12px color-mix(in srgb, var(--safe) 60%, transparent);
        transition: transform .15s ease;
      }
      .dash-range::-moz-range-thumb { width: 12px; height: 12px; border-radius: 50%; background: var(--ink); border: 3px solid var(--panel-solid); }
      .dash-range:active::-webkit-slider-thumb { transform: scale(1.15); }
      .dash-range:focus-visible::-webkit-slider-thumb { box-shadow: 0 0 0 4px color-mix(in srgb, var(--safe) 40%, transparent); }

      .no-scrollbar::-webkit-scrollbar { display: none; }
      .no-scrollbar { scrollbar-width: none; }

      html { scroll-behavior: smooth; }
      @media (prefers-reduced-motion: reduce) {
        html { scroll-behavior: auto; }
        .shimmer, .bar-fraud::after { animation: none !important; }
      }
    `}</style>
  );
}