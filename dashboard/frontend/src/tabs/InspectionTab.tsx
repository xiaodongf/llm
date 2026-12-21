import { useEffect, useState } from "react";
import {
  AlertTriangle,
  BarChart3,
  BookOpen,
  ExternalLink,
  FlaskConical,
  Loader2,
  Play,
  RefreshCw,
  Scale,
  Square,
} from "lucide-react";
import {
  api,
  InspectionCatalog,
  postSSE,
  ReasoningEffort,
  SystemStatus,
  Telemetry,
} from "../api/client";
import { MarkdownView } from "../components/MarkdownView";
import { ThinkingBlock } from "../components/ThinkingBlock";

interface InspectionTabProps {
  status: SystemStatus | null;
  onRefreshStatus: () => void;
  onToast: (msg: string, tone?: "ok" | "err") => void;
}

interface EffortResult {
  effort: ReasoningEffort;
  content: string;
  reasoning_content: string;
  telemetry: Telemetry;
}

export function InspectionTab({ status, onRefreshStatus, onToast }: InspectionTabProps) {
  const [subTab, setSubTab] = useState<"charts" | "reports" | "compare" | "jobs">("charts");
  const [catalog, setCatalog] = useState<InspectionCatalog | null>(null);
  const [selectedChart, setSelectedChart] = useState<string>("");
  const [selectedReport, setSelectedReport] = useState<string>("");

  // Live Reasoning-Effort Comparator state
  const [cmpPrompt, setCmpPrompt] = useState(
    "A cache uses LRU eviction with capacity 2. Operations: put(1,1), put(2,2), get(1), put(3,3), get(2), put(4,4), get(1), get(3), get(4). Return the exact list of get() outputs and a brief explanation."
  );
  const [cmpEfforts, setCmpEfforts] = useState<ReasoningEffort[]>(["off", "low", "high", "xhigh"]);
  const [cmpRunning, setCmpRunning] = useState(false);
  const [cmpActiveEffort, setCmpActiveEffort] = useState<string | null>(null);
  const [cmpResults, setCmpResults] = useState<EffortResult[]>([]);

  // Lab Job Runner state
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [jobLogs, setJobLogs] = useState<string[]>([]);
  const [jobStatus, setJobStatus] = useState<string | null>(null);
  const [confirmStopJob, setConfirmStopJob] = useState<string | null>(null);

  async function loadCatalog() {
    try {
      const cat = await api.getInspectionCatalog();
      setCatalog(cat);
      if (!selectedChart && cat.charts.length > 0) {
        const pref = cat.charts.find((c) => c.filename.includes("moe_router")) || cat.charts[0];
        setSelectedChart(pref.filename);
      }
      if (!selectedReport && cat.reports.length > 0) {
        const pref = cat.reports.find((r) => r.filename.includes("phase3")) || cat.reports[0];
        setSelectedReport(pref.filename);
      }
    } catch (e: any) {
      onToast(e.message || "Failed to load inspection catalog", "err");
    }
  }

  useEffect(() => {
    loadCatalog();
  }, []);

  // Poll active lab job logs
  useEffect(() => {
    if (!activeJobId) return;
    const timer = setInterval(async () => {
      try {
        const j = await api.getJob(activeJobId);
        setJobLogs(j.logs);
        setJobStatus(j.status);
        if (j.status !== "running") {
          clearInterval(timer);
          loadCatalog();
          onRefreshStatus();
        }
      } catch {
        clearInterval(timer);
      }
    }, 1500);
    return () => clearInterval(timer);
  }, [activeJobId]);

  function toggleEffort(ef: ReasoningEffort) {
    setCmpEfforts((prev) =>
      prev.includes(ef) ? prev.filter((x) => x !== ef) : [...prev, ef]
    );
  }

  async function handleCompare() {
    if (cmpEfforts.length === 0) {
      onToast("Select at least one reasoning effort tier.", "err");
      return;
    }
    if (!status?.services.llama_swap.running) {
      onToast("llama-swap is stopped. Start serving in the top bar first.", "err");
      return;
    }
    setCmpRunning(true);
    setCmpResults([]);
    setCmpActiveEffort(null);
    try {
      await postSSE(
        "/api/inspection/compare-effort",
        { prompt: cmpPrompt, model: "qwen4-daily", efforts: cmpEfforts, max_tokens: 1024 },
        (ev, data) => {
          if (ev === "effort_start") setCmpActiveEffort(data.effort);
          else if (ev === "effort_done") {
            setCmpResults((prev) => [...prev, data as EffortResult]);
          } else if (ev === "error") {
            onToast(data.message || "Comparison failed", "err");
          }
        }
      );
    } catch (e: any) {
      onToast(e.message || "Comparison failed", "err");
    } finally {
      setCmpRunning(false);
      setCmpActiveEffort(null);
    }
  }

  async function triggerJob(jobKey: string, stopServingFirst = false) {
    try {
      const res = await api.runJob(jobKey, stopServingFirst);
      if (res.needs_stop_serving) {
        setConfirmStopJob(jobKey);
        return;
      }
      if (!res.ok) {
        onToast(res.message || "Could not start job", "err");
        return;
      }
      setConfirmStopJob(null);
      setActiveJobId(res.job_id || null);
      setJobStatus("running");
      setJobLogs([`Started job ${res.job_id} (${jobKey})...`]);
      onToast(`Started ${jobKey}`, "ok");
      onRefreshStatus();
    } catch (e: any) {
      onToast(e.message || "Failed to trigger job", "err");
    }
  }

  const activeChartObj = catalog?.charts.find((c) => c.filename === selectedChart);
  const activeReportObj = catalog?.reports.find((r) => r.filename === selectedReport);

  return (
    <div className="flex flex-col h-[calc(100vh-106px)] gap-3">
      {/* Sub-navigation bar */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1 bg-[#111622] border border-slate-800 rounded-xl p-1">
          {[
            { id: "charts", label: "Interactive Charts (9)", icon: BarChart3 },
            { id: "reports", label: "Phase 1–4 Reports", icon: BookOpen },
            { id: "compare", label: "Live Effort Comparator", icon: Scale },
            { id: "jobs", label: "Lab Job Runner", icon: FlaskConical },
          ].map((t) => {
            const Icon = t.icon;
            return (
              <button
                key={t.id}
                type="button"
                onClick={() => setSubTab(t.id as any)}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition cursor-pointer ${
                  subTab === t.id
                    ? "bg-sky-500/20 text-sky-200 border border-sky-500/40"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <Icon className="w-3.5 h-3.5" /> {t.label}
              </button>
            );
          })}
        </div>

        <button
          type="button"
          onClick={loadCatalog}
          className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-slate-900 border border-slate-800 hover:border-slate-700 text-xs text-slate-300 cursor-pointer"
        >
          <RefreshCw className="w-3.5 h-3.5" /> Refresh Artifacts
        </button>
      </div>

      {/* Sub-tab 1: Interactive Plotly HTML Charts */}
      {subTab === "charts" && (
        <div className="flex-1 grid grid-cols-1 lg:grid-cols-12 gap-3 min-h-0">
          <aside className="lg:col-span-3 rounded-xl border border-slate-800 bg-[#111622] p-2.5 overflow-y-auto space-y-1.5">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 px-1 pb-1">
              Mechanistic & Behavioral Dashboards
            </div>
            {(catalog?.charts || []).map((c) => (
              <button
                key={c.filename}
                type="button"
                onClick={() => setSelectedChart(c.filename)}
                className={`w-full text-left px-3 py-2 rounded-lg text-xs transition cursor-pointer border ${
                  selectedChart === c.filename
                    ? "bg-sky-500/15 border-sky-500/40 text-white"
                    : "bg-slate-900/50 border-slate-800/80 text-slate-300 hover:bg-slate-800/70"
                }`}
              >
                <div className="font-medium">{c.label}</div>
                <div className="text-[10px] font-mono text-slate-500 mt-0.5 flex justify-between">
                  <span>{c.phase}</span>
                  <span>{c.size_kb} KB</span>
                </div>
              </button>
            ))}
          </aside>

          <div className="lg:col-span-9 rounded-xl border border-slate-800 bg-[#111622] flex flex-col overflow-hidden">
            {activeChartObj ? (
              <>
                <div className="px-3.5 py-2 border-b border-slate-800 bg-[#0e1320] flex items-center justify-between text-xs">
                  <span className="font-mono text-sky-300">{activeChartObj.filename}</span>
                  <a
                    href={activeChartObj.url}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 text-slate-300 hover:text-white"
                  >
                    Open Fullscreen <ExternalLink className="w-3.5 h-3.5" />
                  </a>
                </div>
                <iframe
                  key={activeChartObj.url}
                  src={activeChartObj.url}
                  title={activeChartObj.label}
                  className="w-full flex-1 bg-[#0b101b] border-0"
                />
              </>
            ) : (
              <div className="flex-1 flex items-center justify-center text-xs text-slate-500">
                No Plotly HTML charts found in reports/.
              </div>
            )}
          </div>
        </div>
      )}

      {/* Sub-tab 2: Markdown Reports */}
      {subTab === "reports" && (
        <div className="flex-1 grid grid-cols-1 lg:grid-cols-12 gap-3 min-h-0">
          <aside className="lg:col-span-3 rounded-xl border border-slate-800 bg-[#111622] p-2.5 overflow-y-auto space-y-1.5">
            {(catalog?.reports || []).map((r) => (
              <button
                key={r.filename}
                type="button"
                onClick={() => setSelectedReport(r.filename)}
                className={`w-full text-left px-3 py-2 rounded-lg text-xs transition cursor-pointer border ${
                  selectedReport === r.filename
                    ? "bg-sky-500/15 border-sky-500/40 text-white"
                    : "bg-slate-900/50 border-slate-800/80 text-slate-300 hover:bg-slate-800/70"
                }`}
              >
                <div className="font-medium">{r.label}</div>
                <div className="text-[10px] font-mono text-slate-500">{r.filename}</div>
              </button>
            ))}
          </aside>
          <div className="lg:col-span-9 rounded-xl border border-slate-800 bg-[#111622] p-5 overflow-y-auto">
            {activeReportObj ? (
              <MarkdownView content={activeReportObj.content} />
            ) : (
              <div className="text-xs text-slate-500">Select a report on the left.</div>
            )}
          </div>
        </div>
      )}

      {/* Sub-tab 3: Live Reasoning-Effort Side-by-Side Comparator */}
      {subTab === "compare" && (
        <div className="flex-1 flex flex-col gap-3 min-h-0">
          <div className="rounded-xl border border-slate-800 bg-[#111622] p-3.5 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-xs font-semibold text-slate-200">
                Compare Qwen4 Reasoning Effort Tiers Live (`qwen4-daily`)
              </div>
              <div className="flex items-center gap-1.5">
                {(["off", "low", "high", "xhigh"] as ReasoningEffort[]).map((ef) => (
                  <button
                    key={ef}
                    type="button"
                    onClick={() => toggleEffort(ef)}
                    className={`px-2.5 py-1 rounded-md text-xs font-mono cursor-pointer border ${
                      cmpEfforts.includes(ef)
                        ? "bg-violet-500/25 border-violet-500/40 text-violet-200"
                        : "bg-slate-900 border-slate-800 text-slate-500"
                    }`}
                  >
                    {ef}
                  </button>
                ))}
              </div>
            </div>
            <div className="flex gap-2">
              <textarea
                rows={2}
                value={cmpPrompt}
                onChange={(e) => setCmpPrompt(e.target.value)}
                className="flex-1 bg-slate-900 border border-slate-700 rounded-lg p-2 text-xs text-slate-100"
              />
              <button
                type="button"
                disabled={cmpRunning}
                onClick={handleCompare}
                className="px-4 rounded-lg bg-violet-500 hover:bg-violet-400 disabled:opacity-50 text-slate-950 text-xs font-bold flex items-center gap-1.5 cursor-pointer"
              >
                {cmpRunning ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-3.5 h-3.5 fill-current" />}
                {cmpRunning ? `Running ${cmpActiveEffort || "..."}` : "Compare Live"}
              </button>
            </div>
          </div>

          <div className="flex-1 overflow-y-auto grid grid-cols-1 md:grid-cols-2 gap-3">
            {cmpResults.map((r) => (
              <div
                key={r.effort}
                className="rounded-xl border border-slate-800 bg-[#111622] p-4 flex flex-col gap-2"
              >
                <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                  <span className="px-2 py-0.5 rounded bg-violet-500/20 border border-violet-500/40 text-violet-200 text-xs font-mono font-bold">
                    effort={r.effort}
                  </span>
                  <div className="text-[11px] font-mono text-slate-400 flex gap-2.5">
                    <span>TTFT {r.telemetry.ttft_s ?? "n/a"}s</span>
                    <span className="text-emerald-300">{r.telemetry.decode_tok_per_s} tok/s</span>
                    <span>{r.telemetry.completion_tokens} tok</span>
                    <span>{r.telemetry.latency_s}s</span>
                  </div>
                </div>
                {r.reasoning_content && <ThinkingBlock content={r.reasoning_content} />}
                <MarkdownView content={r.content} />
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Sub-tab 4: GPU-Guarded Lab Job Runner */}
      {subTab === "jobs" && (
        <div className="flex-1 grid grid-cols-1 lg:grid-cols-12 gap-3 min-h-0">
          <div className="lg:col-span-5 space-y-2.5 overflow-y-auto pr-1">
            {confirmStopJob && (
              <div className="rounded-xl border border-amber-500/40 bg-amber-950/30 p-3.5 text-xs space-y-2">
                <div className="flex items-center gap-1.5 font-bold text-amber-300">
                  <AlertTriangle className="w-4 h-4" /> GPU-Guard Confirmation Required
                </div>
                <p className="text-amber-100/90">
                  Running <code>{confirmStopJob}</code> needs GPU VRAM currently held by{" "}
                  <code>llama-swap</code>. Stop serving and launch this lab job?
                </p>
                <div className="flex gap-2">
                  <button
                    type="button"
                    onClick={() => triggerJob(confirmStopJob, true)}
                    className="px-3 py-1.5 rounded-lg bg-amber-400 hover:bg-amber-300 text-slate-950 font-bold cursor-pointer"
                  >
                    Stop Serving & Run
                  </button>
                  <button
                    type="button"
                    onClick={() => setConfirmStopJob(null)}
                    className="px-3 py-1.5 rounded-lg bg-slate-800 text-slate-300 cursor-pointer"
                  >
                    Cancel
                  </button>
                </div>
              </div>
            )}

            {Object.entries(catalog?.lab_jobs || {}).map(([key, spec]) => (
              <div
                key={key}
                className="rounded-xl border border-slate-800 bg-[#111622] p-3.5 flex items-start justify-between gap-3"
              >
                <div>
                  <div className="text-xs font-bold text-white">{spec.label}</div>
                  <p className="text-[11px] text-slate-400 mt-1">{spec.description}</p>
                  <div className="flex gap-2 mt-2 text-[10px] font-mono">
                    <span className="px-1.5 py-0.5 rounded bg-slate-900 border border-slate-800 text-slate-300">
                      {spec.cmd.join(" ")}
                    </span>
                    {spec.min_vram_gb > 0 && (
                      <span className="px-1.5 py-0.5 rounded bg-sky-500/10 border border-sky-500/30 text-sky-300">
                        ≥ {spec.min_vram_gb} GB VRAM
                      </span>
                    )}
                  </div>
                </div>
                <button
                  type="button"
                  disabled={jobStatus === "running"}
                  onClick={() => triggerJob(key, false)}
                  className="shrink-0 px-3 py-1.5 rounded-lg bg-sky-500/20 hover:bg-sky-500/30 border border-sky-500/40 text-sky-200 text-xs font-semibold cursor-pointer disabled:opacity-40"
                >
                  Run
                </button>
              </div>
            ))}
          </div>

          <div className="lg:col-span-7 rounded-xl border border-slate-800 bg-[#0b101b] flex flex-col overflow-hidden">
            <div className="px-3.5 py-2 border-b border-slate-800 bg-[#111622] flex items-center justify-between text-xs">
              <span className="font-mono text-slate-300">
                Lab Job Terminal {activeJobId ? `(${activeJobId} · ${jobStatus})` : ""}
              </span>
              {activeJobId && jobStatus === "running" && (
                <button
                  type="button"
                  onClick={() => api.abortJob(activeJobId)}
                  className="inline-flex items-center gap-1 px-2 py-1 rounded bg-rose-500/20 border border-rose-500/40 text-rose-300 text-[11px] cursor-pointer"
                >
                  <Square className="w-3 h-3 fill-current" /> Abort
                </button>
              )}
            </div>
            <pre className="flex-1 p-3.5 text-[11px] font-mono text-slate-300 overflow-auto whitespace-pre-wrap leading-relaxed">
              {jobLogs.length > 0
                ? jobLogs.join("\n")
                : "Select any allowlisted lab experiment on the left to stream live logs here."}
            </pre>
          </div>
        </div>
      )}
    </div>
  );
}
