import React, { useEffect, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  Compass,
  Database,
  FileBarChart2,
  FlaskConical,
  History,
  Home,
  Layers,
  MessageSquare,
  Settings,
  SlidersHorizontal,
} from "lucide-react";
import { AnalysisStudioPage } from "./pages/AnalysisStudioPage";
import { AskIsaacPage } from "./pages/AskIsaacPage";
import { BlueprintsPage } from "./pages/BlueprintsPage";
import { DataPage } from "./pages/DataPage";
import { ExplorePage } from "./pages/ExplorePage";
import { HomePage } from "./pages/HomePage";
import { ReportsAndHistoryPage } from "./pages/ReportsAndHistoryPage";
import { ScenarioLabPage } from "./pages/ScenarioLabPage";
import { SettingsPage } from "./pages/SettingsPage";
import { api } from "./services/api";

const NAV_ITEMS = [
  { id: "home", label: "Home", icon: Home },
  { id: "data", label: "Data", icon: Database },
  { id: "explore", label: "Explore", icon: Compass },
  { id: "ask", label: "Ask Isaac", icon: MessageSquare },
  { id: "studio", label: "Analysis Studio", icon: FlaskConical },
  { id: "scenario", label: "Scenario Lab", icon: SlidersHorizontal },
  { id: "playbooks", label: "Playbooks", icon: Layers },
  { id: "reports", label: "Reports", icon: FileBarChart2 },
  { id: "history", label: "History", icon: History },
  { id: "settings", label: "Settings", icon: Settings },
];

export default function App() {
  const [activeNav, setActiveNav] = useState<string>("home");
  const [sidebarExpanded, setSidebarExpanded] = useState<boolean>(false);
  const [activeProject, setActiveProject] = useState<any>(null);
  const [datasets, setDatasets] = useState<any[]>([]);
  const [activeDatasetId, setActiveDatasetId] = useState<string | null>(null);
  const [analyses, setAnalyses] = useState<any[]>([]);
  const [registries, setRegistries] = useState<any>(null);
  const [health, setHealth] = useState<any>(null);
  const [authChecked, setAuthChecked] = useState(false);
  const [authLocked, setAuthLocked] = useState(false);
  const [passcode, setPasscode] = useState("");
  const [authError, setAuthError] = useState<string | null>(null);

  // Cross-module handoff state
  const [pendingQuestion, setPendingQuestion] = useState<string | null>(null);
  const [pendingMethod, setPendingMethod] = useState<{ methodId: string; params?: any } | null>(null);
  const [pendingScenarioAnalysisId, setPendingScenarioAnalysisId] = useState<string | null>(null);
  const [pendingHistoryAnalysisId, setPendingHistoryAnalysisId] = useState<string | null>(null);

  const loadWorkspace = async (projId?: string) => {
    const [h, reg, projs] = await Promise.all([api.health(), api.registries(), api.listProjects()]);
    setHealth(h);
    setRegistries(reg);
    const chosen = projs.find((p) => p.id === (projId || activeProject?.id)) || projs[0] || null;
    setActiveProject(chosen);
    if (chosen) {
      const [dsList, anlList] = await Promise.all([api.listDatasets(chosen.id), api.listAnalyses(chosen.id)]);
      setDatasets(dsList);
      setAnalyses(anlList);
      if (dsList.length > 0 && (!activeDatasetId || !dsList.some((d) => d.id === activeDatasetId))) {
        setActiveDatasetId(dsList[0].id);
      } else if (dsList.length === 0) {
        setActiveDatasetId(null);
      }
    }
  };

  useEffect(() => {
    api
      .authStatus()
      .then((st) => {
        if (st.required && !st.authenticated) {
          setAuthLocked(true);
        } else {
          setAuthLocked(false);
          loadWorkspace();
        }
      })
      .catch(() => loadWorkspace())
      .finally(() => setAuthChecked(true));
  }, []);

  const handleLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    setAuthError(null);
    try {
      await api.authLogin(passcode);
      setPasscode("");
      setAuthLocked(false);
      await loadWorkspace();
    } catch (err: any) {
      setAuthError(err.message || "Invalid passcode.");
    }
  };

  if (authChecked && authLocked) {
    return (
      <div className="min-h-screen bg-[#F8FAFC] flex items-center justify-center p-4">
        <form onSubmit={handleLogin} className="w-full max-w-sm bg-white border border-slate-200 rounded-md p-6 shadow-xs space-y-4">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded bg-[#0F2942] flex items-center justify-center font-bold text-white text-sm">I</div>
            <div>
              <div className="text-base font-bold text-[#0F2942] leading-none">Isaac</div>
              <div className="text-[11px] text-slate-500 mt-0.5">Always On Analytics · Private Demo Access</div>
            </div>
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-700 mb-1">Workspace Passcode</label>
            <input
              type="password"
              value={passcode}
              onChange={(e) => setPasscode(e.target.value)}
              placeholder="Enter demo passcode..."
              autoFocus
              className="w-full px-3 py-2 text-sm border border-slate-300 rounded"
            />
          </div>
          {authError && <div className="text-xs text-rose-700 bg-rose-50 border border-rose-200 px-3 py-1.5 rounded">{authError}</div>}
          <button
            type="submit"
            disabled={!passcode.trim()}
            className="w-full py-2 text-xs font-semibold bg-[#1D4ED8] text-white rounded hover:bg-blue-800 disabled:opacity-50"
          >
            Sign In to Isaac
          </button>
        </form>
      </div>
    );
  }

  const handleNavigate = (tab: string, payload?: any) => {
    if (payload?.analysisId) setPendingHistoryAnalysisId(payload.analysisId);
    setActiveNav(tab);
  };

  const handleLaunchQuestion = (question: string) => {
    setPendingQuestion(question);
    setActiveNav("ask");
  };

  const handleLaunchMethod = (methodId: string, params?: any) => {
    setPendingMethod({ methodId, params });
    setActiveNav("studio");
  };

  const handleTransferToScenario = (analysisId: string) => {
    setPendingScenarioAnalysisId(analysisId);
    setActiveNav("scenario");
  };

  const projectId = activeProject?.id || "proj_default";

  return (
    <div className="min-h-screen flex bg-[#F8FAFC] text-slate-900">
      {/* Expandable Left Navigation Sidebar (Restrained Navy / White Working Environment) */}
      <aside
        className={`${
          sidebarExpanded ? "w-56" : "w-16"
        } shrink-0 bg-[#0F2942] text-slate-100 flex flex-col border-r border-slate-800 transition-all duration-200`}
      >
        <div className={`px-3 py-4 border-b border-slate-700/70 flex items-center ${sidebarExpanded ? "justify-between" : "justify-center"}`}>
          <div
            onClick={() => setActiveNav("home")}
            className="cursor-pointer flex items-center gap-2.5 min-w-0"
            title="Isaac — Always On Analytics"
          >
            <div className="w-8 h-8 shrink-0 rounded bg-[#1D4ED8] flex items-center justify-center font-bold text-white text-sm shadow-xs">
              I
            </div>
            {sidebarExpanded && (
              <div className="truncate">
                <div className="text-sm font-bold tracking-wide text-white leading-none">Isaac</div>
                <div className="text-[10px] text-blue-200/80 mt-0.5">Always On Analytics</div>
              </div>
            )}
          </div>
          {sidebarExpanded && (
            <button
              type="button"
              onClick={() => setSidebarExpanded(false)}
              className="p-1 rounded text-slate-300 hover:bg-slate-800 hover:text-white"
              title="Collapse navigation"
            >
              <ChevronLeft className="w-4 h-4" />
            </button>
          )}
        </div>

        {!sidebarExpanded && (
          <div className="px-2 pt-2 pb-1 flex justify-center">
            <button
              type="button"
              onClick={() => setSidebarExpanded(true)}
              className="w-10 h-8 flex items-center justify-center rounded text-slate-300 hover:bg-slate-800 hover:text-white border border-slate-700/60"
              title="Expand navigation"
            >
              <ChevronRight className="w-4 h-4" />
            </button>
          </div>
        )}

        <nav className="flex-1 p-2 space-y-1 overflow-y-auto">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeNav === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveNav(item.id)}
                title={!sidebarExpanded ? item.label : undefined}
                className={`w-full flex items-center ${
                  sidebarExpanded ? "gap-2.5 px-3 justify-start" : "justify-center px-0"
                } py-2 rounded text-xs font-medium transition ${
                  active
                    ? "bg-[#1D4ED8] text-white shadow-xs"
                    : "text-slate-300 hover:bg-slate-800/80 hover:text-white"
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                {sidebarExpanded && <span className="truncate">{item.label}</span>}
              </button>
            );
          })}
        </nav>

        {sidebarExpanded ? (
          <div className="p-3 border-t border-slate-700/70 text-[10px] text-slate-300 space-y-1">
            <div className="flex items-center justify-between">
              <span>Registries</span>
              <span className="font-mono text-blue-200">{health?.registries?.methodologies || 0} methods</span>
            </div>
            <div className="flex items-center justify-between">
              <span>Engine</span>
              <span className="font-mono text-emerald-300">DuckDB · Ready</span>
            </div>
            <div className="flex items-center justify-between">
              <span>LLM</span>
              <span className="font-mono text-blue-200">{health?.llm_provider || "gemini"}</span>
            </div>
          </div>
        ) : (
          <div
            className="p-2.5 border-t border-slate-700/70 flex justify-center"
            title={`${health?.registries?.methodologies || 0} methods · DuckDB · ${health?.llm_provider || "gemini"}`}
          >
            <span className="w-2 h-2 rounded-full bg-emerald-400" />
          </div>
        )}
      </aside>

      {/* Main Content Workspace */}
      <main className="flex-1 min-w-0 p-5 overflow-y-auto">
        <div className="max-w-[1440px] mx-auto">
          {activeNav === "home" && (
            <HomePage
              activeProject={activeProject}
              health={health}
              datasetsCount={datasets.length}
              onRefresh={() => loadWorkspace(projectId)}
              onNavigate={handleNavigate}
              onSelectDataset={setActiveDatasetId}
              onLaunchQuestion={handleLaunchQuestion}
            />
          )}

          {activeNav === "data" && (
            <DataPage
              projectId={projectId}
              datasets={datasets}
              activeDatasetId={activeDatasetId}
              registries={registries}
              onSelectDataset={setActiveDatasetId}
              onRefresh={() => loadWorkspace(projectId)}
              onNavigate={handleNavigate}
            />
          )}

          {activeNav === "explore" && (
            <ExplorePage
              datasets={datasets}
              activeDatasetId={activeDatasetId}
              onSelectDataset={setActiveDatasetId}
              onLaunchQuestion={handleLaunchQuestion}
              onLaunchMethod={handleLaunchMethod}
            />
          )}

          {activeNav === "ask" && (
            <AskIsaacPage
              projectId={projectId}
              datasets={datasets}
              activeDatasetId={activeDatasetId}
              initialQuestion={pendingQuestion}
              onClearInitialQuestion={() => setPendingQuestion(null)}
              onSelectDataset={setActiveDatasetId}
              onTransferToScenario={handleTransferToScenario}
              onRefresh={() => loadWorkspace(projectId)}
            />
          )}

          {activeNav === "studio" && (
            <AnalysisStudioPage
              datasets={datasets}
              activeDatasetId={activeDatasetId}
              registries={registries}
              presetMethod={pendingMethod}
              onClearPreset={() => setPendingMethod(null)}
              onSelectDataset={setActiveDatasetId}
              onTransferToScenario={handleTransferToScenario}
              onRefresh={() => loadWorkspace(projectId)}
            />
          )}

          {activeNav === "scenario" && (
            <ScenarioLabPage
              projectId={projectId}
              activeDatasetId={activeDatasetId}
              transferAnalysisId={pendingScenarioAnalysisId}
              onClearTransfer={() => setPendingScenarioAnalysisId(null)}
            />
          )}

          {(activeNav === "playbooks" || activeNav === "blueprints") && (
            <BlueprintsPage
              projectId={projectId}
              datasets={datasets}
              activeDatasetId={activeDatasetId}
              onSelectDataset={setActiveDatasetId}
              onTransferToScenario={handleTransferToScenario}
              onRefresh={() => loadWorkspace(projectId)}
            />
          )}

          {(activeNav === "reports" || activeNav === "history") && (
            <ReportsAndHistoryPage
              mode={activeNav}
              analyses={analyses}
              initialAnalysisId={pendingHistoryAnalysisId}
              onClearInitial={() => setPendingHistoryAnalysisId(null)}
              onTransferToScenario={handleTransferToScenario}
              onRefresh={() => loadWorkspace(projectId)}
            />
          )}

          {activeNav === "settings" && <SettingsPage projectId={projectId} />}
        </div>
      </main>
    </div>
  );
}
