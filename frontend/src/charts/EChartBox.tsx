import React, { useEffect, useRef } from "react";
import * as echarts from "echarts";
import { Download } from "lucide-react";

interface EChartBoxProps {
  title: string;
  subtitle?: string;
  option: Record<string, any>;
  height?: number;
}

export const EChartBox: React.FC<EChartBoxProps> = ({
  title,
  subtitle,
  option,
  height = 300,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const instanceRef = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    if (!containerRef.current) return;
    const chart = echarts.init(containerRef.current);
    instanceRef.current = chart;
    chart.setOption(option, true);

    const observer = new ResizeObserver(() => {
      chart.resize();
    });
    observer.observe(containerRef.current);

    return () => {
      observer.disconnect();
      chart.dispose();
      instanceRef.current = null;
    };
  }, [option]);

  const handleDownloadPng = () => {
    if (!instanceRef.current) return;
    const url = instanceRef.current.getDataURL({
      type: "png",
      pixelRatio: 2,
      backgroundColor: "#ffffff",
    });
    const a = document.createElement("a");
    a.href = url;
    a.download = `${title.toLowerCase().replace(/[^a-z0-9]+/g, "_")}.png`;
    a.click();
  };

  return (
    <div className="bg-white border border-slate-200 rounded-md p-4">
      <div className="flex items-start justify-between gap-2 mb-2">
        <div>
          <h4 className="text-sm font-semibold text-slate-900">{title}</h4>
          {subtitle && <p className="text-xs text-slate-500 mt-0.5">{subtitle}</p>}
        </div>
        <button
          type="button"
          onClick={handleDownloadPng}
          title="Download chart PNG"
          className="no-print inline-flex items-center gap-1 px-2 py-1 text-xs text-slate-600 hover:text-blue-700 hover:bg-slate-100 rounded border border-slate-200"
        >
          <Download className="w-3.5 h-3.5" /> PNG
        </button>
      </div>
      <div ref={containerRef} style={{ width: "100%", height: `${height}px` }} />
    </div>
  );
};
