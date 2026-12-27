import React, { useEffect, useState } from "react";
import { RotateCcw } from "lucide-react";

export interface CanvasNode {
  id: string;
  label: string;
  subtitle?: string;
  kind: "source" | "join" | "analysis" | "output" | "warning";
  x: number;
  y: number;
  meta?: Record<string, any>;
}

export interface CanvasEdge {
  from: string;
  to: string;
  label?: string;
}

interface VisualNodeCanvasProps {
  title: string;
  nodes: CanvasNode[];
  edges: CanvasEdge[];
  height?: number;
}

const NODE_STYLE: Record<CanvasNode["kind"], string> = {
  source: "bg-white border-slate-300 text-[#0F2942]",
  join: "bg-blue-50 border-blue-400 text-[#0F2942]",
  analysis: "bg-indigo-50 border-indigo-400 text-[#0F2942]",
  output: "bg-emerald-50 border-emerald-500 text-emerald-950",
  warning: "bg-rose-50 border-rose-400 text-rose-950",
};

const KIND_BADGE: Record<CanvasNode["kind"], string> = {
  source: "SOURCE",
  join: "JOIN / GRAIN",
  analysis: "STEP",
  output: "OUTPUT",
  warning: "INFLATION RISK",
};

export const VisualNodeCanvas: React.FC<VisualNodeCanvasProps> = ({
  title,
  nodes,
  edges,
  height = 290,
}) => {
  const [positions, setPositions] = useState<Record<string, { x: number; y: number }>>({});
  const [dragging, setDragging] = useState<{ id: string; startX: number; startY: number; origX: number; origY: number } | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const resetLayout = () => {
    const map: Record<string, { x: number; y: number }> = {};
    nodes.forEach((n) => {
      map[n.id] = { x: n.x, y: n.y };
    });
    setPositions(map);
  };

  useEffect(() => {
    resetLayout();
  }, [nodes.map((n) => `${n.id}:${n.x}:${n.y}`).join("|")]);

  const getPos = (n: CanvasNode) => positions[n.id] || { x: n.x, y: n.y };
  const selectedNode = nodes.find((n) => n.id === selectedId) || null;

  return (
    <div className="border border-slate-200 rounded-md bg-slate-50/70 overflow-hidden">
      <div className="px-3 py-2 bg-white border-b border-slate-200 flex items-center justify-between text-xs">
        <div className="font-semibold text-[#0F2942]">
          {title} <span className="font-normal text-slate-500">· Drag nodes to rearrange, click to inspect</span>
        </div>
        <button
          type="button"
          onClick={resetLayout}
          className="inline-flex items-center gap-1 px-2 py-0.5 text-[11px] text-slate-600 border border-slate-200 rounded hover:bg-slate-50"
        >
          <RotateCcw className="w-3 h-3" /> Reset Layout
        </button>
      </div>

      <div
        className="relative select-none overflow-x-auto"
        style={{ height }}
        onPointerMove={(e) => {
          if (!dragging) return;
          const dx = e.clientX - dragging.startX;
          const dy = e.clientY - dragging.startY;
          setPositions((prev) => ({
            ...prev,
            [dragging.id]: {
              x: Math.max(8, dragging.origX + dx),
              y: Math.max(8, Math.min(height - 76, dragging.origY + dy)),
            },
          }));
        }}
        onPointerUp={() => setDragging(null)}
        onPointerLeave={() => setDragging(null)}
      >
        {/* SVG Edges Layer */}
        <svg className="absolute inset-0 w-full h-full pointer-events-none" style={{ minWidth: 760 }}>
          <defs>
            <marker id="isaac-arrow" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto">
              <path d="M0,0 L0,6 L7,3 z" fill="#64748B" />
            </marker>
          </defs>
          {edges.map((ed, idx) => {
            const nFrom = nodes.find((n) => n.id === ed.from);
            const nTo = nodes.find((n) => n.id === ed.to);
            if (!nFrom || !nTo) return null;
            const p1 = getPos(nFrom);
            const p2 = getPos(nTo);
            const x1 = p1.x + 178;
            const y1 = p1.y + 32;
            const x2 = p2.x;
            const y2 = p2.y + 32;
            const mx = (x1 + x2) / 2;
            return (
              <g key={idx}>
                <path
                  d={`M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`}
                  fill="none"
                  stroke="#94A3B8"
                  strokeWidth={2}
                  markerEnd="url(#isaac-arrow)"
                />
                {ed.label && (
                  <text
                    x={mx}
                    y={(y1 + y2) / 2 - 5}
                    textAnchor="middle"
                    fill="#334155"
                    fontSize={10}
                    fontWeight={600}
                  >
                    {ed.label}
                  </text>
                )}
              </g>
            );
          })}
        </svg>

        {/* Draggable Nodes Layer */}
        {nodes.map((n) => {
          const p = getPos(n);
          return (
            <div
              key={n.id}
              onPointerDown={(e) => {
                e.stopPropagation();
                setSelectedId(n.id);
                setDragging({ id: n.id, startX: e.clientX, startY: e.clientY, origX: p.x, origY: p.y });
              }}
              style={{ left: p.x, top: p.y, width: 178 }}
              className={`absolute cursor-grab active:cursor-grabbing rounded-md border px-2.5 py-2 shadow-sm transition-shadow ${NODE_STYLE[n.kind]} ${
                selectedId === n.id ? "ring-2 ring-[#1D4ED8]" : ""
              }`}
            >
              <div className="text-[9px] font-bold tracking-wider uppercase opacity-70">{KIND_BADGE[n.kind]}</div>
              <div className="text-xs font-semibold truncate">{n.label}</div>
              {n.subtitle && <div className="text-[10px] opacity-80 truncate mt-0.5">{n.subtitle}</div>}
            </div>
          );
        })}
      </div>

      {selectedNode && selectedNode.meta && Object.keys(selectedNode.meta).length > 0 && (
        <div className="px-3 py-2 bg-white border-t border-slate-200 text-[11px] flex flex-wrap items-center gap-3 text-slate-700">
          <span className="font-semibold text-[#0F2942]">Inspecting: {selectedNode.label}</span>
          {Object.entries(selectedNode.meta).map(([k, v]) => (
            <span key={k} className="bg-slate-100 px-2 py-0.5 rounded">
              <strong>{k}:</strong> {String(v)}
            </span>
          ))}
        </div>
      )}
    </div>
  );
};
