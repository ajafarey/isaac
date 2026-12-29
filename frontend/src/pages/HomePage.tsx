import React, { useState } from "react";
import {
  ArrowRight,
  Compass,
  Database,
  FileBarChart2,
  FlaskConical,
  GitMerge,
  Layers,
  MessageSquare,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Users,
} from "lucide-react";
import { api } from "../services/api";

interface HomePageProps {
  activeProject: any;
  health: any;
  datasetsCount: number;
  onRefresh: () => Promise<void>;
  onNavigate: (tab: string, payload?: any) => void;
  onSelectDataset: (id: string) => void;
  onLaunchQuestion: (question: string) => void;
}

const FIVE_QUESTIONS = [
  { label: "Describe", question: "What happened?", detail: "Automated KPI benchmarking, distributions & trends" },
  { label: "Diagnose", question: "Why did it happen?", detail: "Exact mathematical driver decomposition & fatigue detection" },
  { label: "Predict", question: "What happens next?", detail: "Holdout-validated forecasting, ML & probabilistic CLV" },
  { label: "Prescribe", question: "What should we do?", detail: "Response curves, constrained optimization & Scenario Lab" },
  { label: "Evaluate", question: "Did it work?", detail: "Bayesian MMM, Geo-Lift, A/B testing & Causal Double ML" },
];

const INTERACTION_MODES = [
  {
    badge: "Mode 01",
    title: "Explore",
    nav: "explore",
    icon: Compass,
    desc: "Upload or connect any dataset and receive immediate automated profiling, data quality audits, KPI scorecards, and ranked discoveries before asking a single question.",
    cta: "Open Explore",
  },
  {
    badge: "Mode 02",
    title: "Ask Isaac",
    nav: "ask",
    icon: MessageSquare,
    desc: "Interrogate business performance in plain English with persistent conversational memory. Every number is computed deterministically in Python/DuckDB and verified post-generation.",
    cta: "Start Asking Isaac",
  },
  {
    badge: "Mode 03",
    title: "Run & Optimize",
    nav: "studio",
    icon: FlaskConical,
    desc: "Point-and-click execution across 31 registered analytical methodologies—from Equation Discovery and Bayesian MMM to Scenario Lab simulation and L5 activation.",
    cta: "Open Analysis Studio",
  },
];

const CAPABILITY_PILLARS = [
  {
    icon: GitMerge,
    title: "Unified Data & 17 Live Connectors",
    desc: "Ingest CSV/Parquet/Excel up to 1M+ rows or sync BigQuery, Meta, Google Ads, DV360, Klaviyo, and Shopify. Unify disparate grains with AI Auto-Match, Visual DAG Canvas, and 0% metric-inflation audits.",
    nav: "data",
  },
  {
    icon: Compass,
    title: "Automated KPI Diagnostics",
    desc: "Reconcile ROAS, Revenue, CPA, CPM, CTR, and Conversion Rate shifts into exact mathematical contributions versus channel/geo mix-shift—without double counting.",
    nav: "studio",
  },
  {
    icon: FlaskConical,
    title: "Marketing Science & Causal AI",
    desc: "Bayesian MCMC MMM with credible intervals, Chernozhukov Double ML & Causal Forests, Boosted Trees + SHAP, Kaplan-Meier Survival + BG/NBD CLV, Geo-Lift, and Empirical Power Planning.",
    nav: "studio",
  },
  {
    icon: Users,
    title: "Audience Intelligence & Ecosystem Bridge",
    desc: "Optimal-k Clustering, PCA Factor Analysis, and Multi-Class Lookalike Classifiers wired natively to SyntheticUSA Census TAM denominators and Common Ground client intelligence.",
    nav: "settings",
  },
  {
    icon: SlidersHorizontal,
    title: "Scenario Lab & L5 Activation Hub",
    desc: "Simulate budget reallocations, goal-seek revenue targets under contractual locks, and propose guardrailed L5 updates across 16 digital activation and investment APIs with Director approval and rollback.",
    nav: "scenario",
  },
  {
    icon: FileBarChart2,
    title: "Reusable Playbooks & Executive Deliverables",
    desc: "Convert any completed investigation into a versioned Playbook and export editable PowerPoint decks with native charts, formula-driven Excel workbooks, native PDF briefs, and Validation JSON.",
    nav: "playbooks",
  },
];

export const HomePage: React.FC<HomePageProps> = ({
  activeProject,
  health,
  datasetsCount,
  onRefresh,
  onNavigate,
  onSelectDataset,
  onLaunchQuestion,
}) => {
  const [loadingDemo, setLoadingDemo] = useState(false);
  const [demoNotice, setDemoNotice] = useState<string | null>(null);

  const handleLoadShowcase = async (goTo: "explore" | "ask" | "data" = "explore") => {
    const pid = activeProject?.id || "proj_default";
    setLoadingDemo(true);
    setDemoNotice(null);
    try {
      const res = await api.loadShowcase(pid);
      await onRefresh();
      if (res.primary_dataset_id) {
        onSelectDataset(res.primary_dataset_id);
      }
      setDemoNotice(
        `Loaded Meridian Flagship Showcase (${res.datasets?.length || 3} coordinated datasets ready across Explore, Ask Isaac, Engineer, Studio & Scenario Lab).`
      );
      if (goTo === "ask") {
        onLaunchQuestion("Why did Paid Social ROAS decline in November 2025?");
      } else {
        onNavigate(goTo);
      }
    } catch (e: any) {
      setDemoNotice(e.message || "Could not load showcase dataset.");
    } finally {
      setLoadingDemo(false);
    }
  };

  return (
    <div className="space-y-8 pb-10">
      {/* Executive Hero Banner */}
      <section className="relative overflow-hidden rounded-xl bg-gradient-to-br from-[#0B1F33] via-[#0F2942] to-[#163A5F] text-white border border-slate-800 shadow-sm">
        <div
          className="absolute inset-0 opacity-10 pointer-events-none"
          style={{
            backgroundImage:
              "linear-gradient(to right, rgba(255,255,255,0.22) 1px, transparent 1px), linear-gradient(to bottom, rgba(255,255,255,0.22) 1px, transparent 1px)",
            backgroundSize: "44px 44px",
          }}
        />
        <div className="relative px-8 py-11 lg:px-12 lg:py-14 max-w-5xl space-y-6">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-white/10 border border-white/15 text-[11px] font-medium tracking-wide text-blue-100">
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
            ISAAC · ALWAYS ON ANALYTICS PLATFORM
          </div>

          <div className="space-y-3">
            <h1 className="text-3xl lg:text-4xl font-semibold tracking-tight text-white leading-tight">
              Decision-grade marketing science and enterprise analytics—without writing a line of code.
            </h1>
            <p className="text-sm lg:text-base text-slate-200/90 max-w-3xl leading-relaxed">
              Isaac separates AI reasoning from deterministic computation. Connect disparate media, owned-channel, and commerce data; diagnose performance drivers; run Bayesian MMM and causal inference; optimize investment in Scenario Lab; and activate under enterprise governance.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3 pt-1">
            <button
              type="button"
              disabled={loadingDemo}
              onClick={() => handleLoadShowcase("explore")}
              className="inline-flex items-center gap-2 px-5 py-2.5 text-xs font-semibold bg-[#1D4ED8] hover:bg-blue-600 text-white rounded-md shadow-xs transition disabled:opacity-60"
            >
              <Sparkles className="w-4 h-4" />
              {loadingDemo ? "Loading Flagship Demo..." : "Launch Flagship Showcase Demo"}
            </button>
            <button
              type="button"
              onClick={() => onNavigate("ask")}
              className="inline-flex items-center gap-2 px-5 py-2.5 text-xs font-semibold bg-white/10 hover:bg-white/15 text-white border border-white/20 rounded-md transition"
            >
              <MessageSquare className="w-4 h-4" /> Ask Isaac
            </button>
            <button
              type="button"
              onClick={() => onNavigate("data")}
              className="inline-flex items-center gap-2 px-4 py-2.5 text-xs font-medium text-blue-100 hover:text-white transition"
            >
              <Database className="w-4 h-4" /> Upload or Connect Data <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>

          {/* Quiet Architectural Telemetry Bar */}
          <div className="pt-5 border-t border-white/15 grid grid-cols-2 sm:grid-cols-4 gap-4 text-xs">
            <div>
              <div className="text-lg font-semibold text-white tabular-nums">{health?.registries?.methodologies || 31}</div>
              <div className="text-[11px] text-blue-200/80">Registered Methodologies</div>
            </div>
            <div>
              <div className="text-lg font-semibold text-white tabular-nums">17</div>
              <div className="text-[11px] text-blue-200/80">Warehouse, Paid & Owned Connectors</div>
            </div>
            <div>
              <div className="text-lg font-semibold text-white tabular-nums">16</div>
              <div className="text-[11px] text-blue-200/80">L5 Activation & Investment APIs</div>
            </div>
            <div>
              <div className="text-lg font-semibold text-emerald-300 tabular-nums">100%</div>
              <div className="text-[11px] text-blue-200/80">Deterministic Verified Numbers</div>
            </div>
          </div>
        </div>
      </section>

      {demoNotice && (
        <div className="text-xs bg-emerald-50 border border-emerald-200 text-emerald-900 px-4 py-2.5 rounded-md">
          {demoNotice}
        </div>
      )}

      {/* Five Categories of Business Questions */}
      <section className="space-y-3">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-500">Analytical Coverage</h2>
            <p className="text-base font-semibold text-[#0F2942] mt-0.5">Five categories of business questions, one unified engine</p>
          </div>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
          {FIVE_QUESTIONS.map((q) => (
            <div key={q.label} className="bg-white border border-slate-200 rounded-lg p-4 space-y-1.5">
              <div className="text-[11px] font-bold uppercase tracking-wider text-[#1D4ED8]">{q.label}</div>
              <div className="text-sm font-semibold text-[#0F2942]">{q.question}</div>
              <p className="text-xs text-slate-600 leading-relaxed">{q.detail}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Three Primary Interaction Modes */}
      <section className="space-y-3">
        <div>
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-500">Workspace Experience</h2>
          <p className="text-base font-semibold text-[#0F2942] mt-0.5">Built for executives, strategists, media planners, and data scientists</p>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {INTERACTION_MODES.map((m) => {
            const Icon = m.icon;
            return (
              <div
                key={m.title}
                className="bg-white border border-slate-200 rounded-lg p-5 flex flex-col justify-between gap-4 hover:border-blue-300 transition"
              >
                <div className="space-y-2.5">
                  <div className="flex items-center justify-between">
                    <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-500 bg-slate-100 px-2 py-0.5 rounded">
                      {m.badge}
                    </span>
                    <Icon className="w-4 h-4 text-[#1D4ED8]" />
                  </div>
                  <h3 className="text-base font-semibold text-[#0F2942]">{m.title}</h3>
                  <p className="text-xs text-slate-600 leading-relaxed">{m.desc}</p>
                </div>
                <button
                  type="button"
                  onClick={() => onNavigate(m.nav)}
                  className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#1D4ED8] hover:text-blue-800"
                >
                  {m.cta} <ArrowRight className="w-3.5 h-3.5" />
                </button>
              </div>
            );
          })}
        </div>
      </section>

      {/* Six Core Architectural Pillars */}
      <section className="space-y-3">
        <div>
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-500">Platform Architecture</h2>
          <p className="text-base font-semibold text-[#0F2942] mt-0.5">End-to-end intelligence from ingestion to permissioned activation</p>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {CAPABILITY_PILLARS.map((p) => {
            const Icon = p.icon;
            return (
              <div
                key={p.title}
                onClick={() => onNavigate(p.nav)}
                className="cursor-pointer bg-white border border-slate-200 rounded-lg p-4 space-y-2 hover:border-blue-400 hover:bg-blue-50/20 transition"
              >
                <div className="flex items-center gap-2">
                  <div className="w-7 h-7 rounded bg-blue-50 border border-blue-100 flex items-center justify-center text-[#1D4ED8]">
                    <Icon className="w-4 h-4" />
                  </div>
                  <h3 className="text-xs font-semibold text-[#0F2942]">{p.title}</h3>
                </div>
                <p className="text-xs text-slate-600 leading-relaxed">{p.desc}</p>
              </div>
            );
          })}
        </div>
      </section>

      {/* Enterprise Governance & Flagship Showcase Footer Strip */}
      <section className="bg-white border border-slate-200 rounded-lg p-5 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div className="space-y-1 max-w-2xl">
          <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#0F2942]">
            <ShieldCheck className="w-4 h-4 text-emerald-700" />
            Meridian Consumer Goods — Pre-Loaded Flagship Demo Environment ({datasetsCount > 0 ? `${datasetsCount} dataset(s) ready` : "Ready to Load"})
          </div>
          <p className="text-xs text-slate-600 leading-relaxed">
            Engineered with known ground-truth Adstock & Hill saturation, a planted November Paid Social ROAS drop & creative fatigue asset, a +22% TX/CO Geo-Lift experiment, confounded promo treatment for Double ML, customer-level BG/NBD CLV & SyntheticUSA spine columns, and a multi-grain POS companion for Engineer joins.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            disabled={loadingDemo}
            onClick={() => handleLoadShowcase("ask")}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold bg-[#0F2942] text-white rounded-md hover:bg-slate-800 disabled:opacity-50"
          >
            <Layers className="w-3.5 h-3.5" /> Try Demo Diagnosis in Ask Isaac
          </button>
          <button
            type="button"
            disabled={loadingDemo}
            onClick={() => handleLoadShowcase("data")}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium bg-white border border-slate-300 text-slate-700 rounded-md hover:bg-slate-50 disabled:opacity-50"
          >
            {loadingDemo ? "Loading..." : "Load / Refresh Showcase Data"}
          </button>
        </div>
      </section>
    </div>
  );
};
