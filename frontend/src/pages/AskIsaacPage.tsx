import React, { useEffect, useState } from "react";
import { MessageSquare, PanelLeftClose, PanelLeftOpen, Send } from "lucide-react";
import { AnalysisResultView } from "../components/AnalysisResultView";
import { api } from "../services/api";

interface AskIsaacPageProps {
  projectId: string;
  datasets: any[];
  activeDatasetId: string | null;
  initialQuestion?: string | null;
  onClearInitialQuestion?: () => void;
  onSelectDataset: (id: string) => void;
  onTransferToScenario: (analysisId: string) => void;
  onRefresh: () => Promise<void>;
}

const EXAMPLE_PROMPTS = [
  "Why did ROAS decline in November?",
  "Which media channels have the strongest relationship with revenue?",
  "Are there diminishing returns in paid social?",
  "How much of our revenue variation is explained by seasonality?",
  "Which markets are underperforming?",
  "Are our campaigns experiencing creative fatigue?",
  "What else should I know about this dataset?",
];

export const AskIsaacPage: React.FC<AskIsaacPageProps> = ({
  projectId,
  datasets,
  activeDatasetId,
  initialQuestion,
  onClearInitialQuestion,
  onSelectDataset,
  onTransferToScenario,
  onRefresh,
}) => {
  const [conversations, setConversations] = useState<any[]>([]);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [messages, setMessages] = useState<any[]>([]);
  const [sessionCtx, setSessionCtx] = useState<any>(null);
  const [bpSavedMsg, setBpSavedMsg] = useState<string | null>(null);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [activeResult, setActiveResult] = useState<any>(null);
  const [leftCollapsed, setLeftCollapsed] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadThread = async (conv: any) => {
    try {
      const msgs = await api.getConversationMessages(conv.id);
      setConversationId(conv.id);
      setSessionCtx(conv.session_context || null);
      setMessages(msgs);
      const lastWithAnalysis = [...msgs].reverse().find((m) => m.analysis);
      setActiveResult(lastWithAnalysis?.analysis || null);
      if (conv.dataset_id && conv.dataset_id !== activeDatasetId && datasets.some((d) => d.id === conv.dataset_id)) {
        onSelectDataset(conv.dataset_id);
      }
    } catch (e: any) {
      setError(e.message);
    }
  };

  const refreshConversations = async (autoResume = false) => {
    try {
      const list = await api.listConversations(projectId);
      setConversations(list);
      if (autoResume && !initialQuestion && list.length > 0) {
        const matchForDs = activeDatasetId ? list.find((c) => c.dataset_id === activeDatasetId) : null;
        await loadThread(matchForDs || list[0]);
      }
    } catch {
      // ignore initial list failure
    }
  };

  useEffect(() => {
    refreshConversations(true);
  }, [projectId]);

  const sendQuestion = async (q: string) => {
    if (!activeDatasetId || !q.trim() || busy) return;
    setBusy(true);
    setError(null);
    setMessages((prev) => [...prev, { role: "user", content: q.trim() }]);
    setInput("");
    try {
      const resp = await api.askIsaac(projectId, activeDatasetId, q.trim(), conversationId);
      setConversationId(resp.conversation_id);
      if (resp.session_context) setSessionCtx(resp.session_context);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: resp.answer,
          steps: resp.steps,
          follow_ups: resp.follow_ups,
          reasoning_mode: resp.reasoning_mode,
          analysis: resp.analysis,
        },
      ]);
      setActiveResult(resp.analysis);
      await refreshConversations(false);
      await onRefresh();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => {
    if (initialQuestion && activeDatasetId) {
      sendQuestion(initialQuestion);
      onClearInitialQuestion?.();
    }
  }, [initialQuestion, activeDatasetId]);

  if (!activeDatasetId) {
    return (
      <div className="bg-white border border-slate-200 rounded-md p-8 text-center text-xs text-slate-600">
        Load or upload a dataset first to interrogate it with Ask Isaac.
      </div>
    );
  }

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-2.5">
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setLeftCollapsed(!leftCollapsed)}
            className="p-1.5 rounded border border-slate-300 bg-white text-slate-600 hover:bg-slate-50"
            title={leftCollapsed ? "Expand conversation pane" : "Collapse conversation pane"}
          >
            {leftCollapsed ? <PanelLeftOpen className="w-4 h-4" /> : <PanelLeftClose className="w-4 h-4" />}
          </button>
          <div>
            <h2 className="text-base font-semibold text-[#0F2942]">Ask Isaac — Conversational Analytics</h2>
            <p className="text-[11px] text-slate-500">Natural language intent mapped to verified DuckDB/Python computation</p>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {conversations.length > 0 && (
            <select
              value={conversationId || ""}
              onChange={(e) => {
                const picked = conversations.find((c) => c.id === e.target.value);
                if (picked) loadThread(picked);
              }}
              className="px-2.5 py-1.5 text-xs border border-slate-300 rounded bg-white max-w-[230px]"
              title="Resume saved conversation thread"
            >
              <option value="">Recent Threads ({conversations.length})...</option>
              {conversations.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.title}
                </option>
              ))}
            </select>
          )}
          <select
            value={activeDatasetId}
            onChange={(e) => {
              const nextDs = e.target.value;
              onSelectDataset(nextDs);
              const existing = conversations.find((c) => c.dataset_id === nextDs);
              if (existing) {
                loadThread(existing);
              } else {
                setConversationId(null);
                setMessages([]);
                setSessionCtx(null);
                setActiveResult(null);
              }
            }}
            className="px-2.5 py-1.5 text-xs border border-slate-300 rounded bg-white"
          >
            {datasets.map((d) => (
              <option key={d.id} value={d.id}>
                {d.name}
              </option>
            ))}
          </select>
          <button
            type="button"
            onClick={() => {
              setConversationId(null);
              setMessages([]);
              setSessionCtx(null);
              setActiveResult(null);
            }}
            className="px-2.5 py-1.5 text-xs border border-slate-300 rounded bg-white text-slate-700 hover:bg-slate-50"
          >
            New Thread
          </button>
          {conversationId && (
            <button
              type="button"
              onClick={async () => {
                const bp = await api.saveConversationAsBlueprint({
                  conversation_id: conversationId,
                  name: `Workflow — ${new Date().toLocaleDateString()}`,
                });
                setBpSavedMsg(`Saved multi-step blueprint "${bp.name}"`);
                setTimeout(() => setBpSavedMsg(null), 3500);
              }}
              className="px-2.5 py-1.5 text-xs bg-[#0F2942] text-white rounded hover:bg-slate-800"
            >
              Save Thread as Blueprint
            </button>
          )}
        </div>
      </div>

      {bpSavedMsg && (
        <div className="text-xs text-emerald-800 bg-emerald-50 border border-emerald-200 px-3 py-1.5 rounded">
          {bpSavedMsg}
        </div>
      )}

      {/* Active Conversational Memory Bar (P1 #15) */}
      {conversationId && sessionCtx && (
        <div className="bg-slate-50 border border-slate-200 rounded-md px-3 py-2 text-[11px] text-slate-700 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
            <span className="font-semibold text-[#0F2942]">Active Context Memory:</span>
            <span>
              <strong>Filters:</strong>{" "}
              {sessionCtx.applied_filters?.length
                ? sessionCtx.applied_filters.map((f: any) => `${f.column} ${f.op} ${f.value}`).join(" AND ")
                : "None"}
            </span>
            {sessionCtx.comparison_period && (
              <span>
                <strong>Period:</strong> {sessionCtx.comparison_period}
                {sessionCtx.compare_yoy ? " (YoY)" : ""}
              </span>
            )}
            {sessionCtx.selected_metrics?.length > 0 && (
              <span>
                <strong>Metric:</strong> {sessionCtx.selected_metrics.join(", ")}
              </span>
            )}
            {sessionCtx.group_by && (
              <span>
                <strong>Breakdown:</strong> {sessionCtx.group_by}
              </span>
            )}
          </div>
          <button
            type="button"
            onClick={async () => {
              const r = await api.resetConversationContext(conversationId);
              setSessionCtx(r.session_context);
            }}
            className="text-[11px] font-medium text-blue-700 hover:underline"
          >
            Reset Context
          </button>
        </div>
      )}

      {/* Split-Pane Workspace */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
        {!leftCollapsed && (
          <div className="lg:col-span-4 bg-white border border-slate-200 rounded-md flex flex-col h-[calc(100vh-175px)] min-h-[520px]">
            <div className="flex-1 overflow-y-auto p-3 space-y-3">
              {messages.length === 0 && (
                <div className="space-y-2">
                  <div className="text-xs text-slate-500">Ask any business question or click an example:</div>
                  <div className="space-y-1.5">
                    {EXAMPLE_PROMPTS.map((p) => (
                      <button
                        key={p}
                        type="button"
                        onClick={() => sendQuestion(p)}
                        className="w-full text-left text-xs px-2.5 py-2 rounded border border-slate-200 bg-slate-50 hover:bg-blue-50/60 hover:border-blue-300 text-slate-700"
                      >
                        {p}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {messages.map((m, idx) => (
                <div
                  key={idx}
                  className={`p-2.5 rounded text-xs ${
                    m.role === "user"
                      ? "bg-[#0F2942] text-white ml-6"
                      : "bg-slate-50 border border-slate-200 text-slate-800 mr-2"
                  }`}
                >
                  <div className="whitespace-pre-wrap leading-relaxed">{m.content}</div>
                  {m.steps && (
                    <div className="mt-2 pt-1.5 border-t border-slate-200 space-y-0.5 text-[10px] text-slate-500">
                      {m.steps.map((s: string, i: number) => (
                        <div key={i}>• {s}</div>
                      ))}
                    </div>
                  )}
                  {m.analysis && (
                    <button
                      type="button"
                      onClick={() => setActiveResult(m.analysis)}
                      className="mt-2 text-[11px] font-medium text-[#1D4ED8] hover:underline"
                    >
                      Inspect charts & methodology →
                    </button>
                  )}
                </div>
              ))}

              {busy && (
                <div className="p-2.5 rounded bg-blue-50 border border-blue-200 text-xs text-blue-800">
                  Selecting registered methodology and executing verified calculation...
                </div>
              )}
              {error && <div className="p-2.5 rounded bg-rose-50 border border-rose-200 text-xs text-rose-800">{error}</div>}
            </div>

            <form
              onSubmit={(e) => {
                e.preventDefault();
                sendQuestion(input);
              }}
              className="p-2.5 border-t border-slate-200 flex items-center gap-2 bg-slate-50"
            >
              <input
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder="Ask a question about your data..."
                className="flex-1 px-2.5 py-1.5 text-xs border border-slate-300 rounded bg-white"
              />
              <button
                type="submit"
                disabled={busy || !input.trim()}
                className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium bg-[#1D4ED8] text-white rounded hover:bg-blue-800 disabled:opacity-50"
              >
                <Send className="w-3.5 h-3.5" /> Ask
              </button>
            </form>
          </div>
        )}

        {/* Right Result Pane */}
        <div className={`${leftCollapsed ? "lg:col-span-12" : "lg:col-span-8"} min-h-[520px]`}>
          {activeResult ? (
            <AnalysisResultView
              result={activeResult}
              onTransferToScenario={onTransferToScenario}
              onFollowUp={(fq) => sendQuestion(fq)}
              onSaved={onRefresh}
            />
          ) : (
            <div className="bg-white border border-slate-200 rounded-md p-12 text-center space-y-2">
              <MessageSquare className="w-8 h-8 text-slate-300 mx-auto" />
              <div className="text-sm font-medium text-slate-700">Interactive Findings Canvas</div>
              <p className="text-xs text-slate-500 max-w-md mx-auto">
                Ask a business question on the left to execute registered calculations and render interactive charts, tables, recommendations, and expandable methodology here.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
