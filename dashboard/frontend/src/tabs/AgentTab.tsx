import { useRef, useState } from "react";
import {
  CheckCircle2,
  FolderOpen,
  Play,
  Shield,
  ShieldAlert,
  Square,
  Terminal,
  Wrench,
  XCircle,
} from "lucide-react";
import {
  api,
  postSSE,
  ReasoningEffort,
  SystemModelsInfo,
  SystemStatus,
} from "../api/client";
import { MarkdownView } from "../components/MarkdownView";
import { ThinkingBlock } from "../components/ThinkingBlock";

interface AgentTabProps {
  status: SystemStatus | null;
  modelsInfo: SystemModelsInfo | null;
  onToast: (msg: string, tone?: "ok" | "err") => void;
}

interface TimelineItem {
  id: string;
  type: string;
  turn?: number;
  data: any;
}

export function AgentTab({ status, modelsInfo, onToast }: AgentTabProps) {
  const defaultWs = modelsInfo?.default_workspaces?.[0] || "/home/xiaodong/workspace/llm";
  const [workspace, setWorkspace] = useState(defaultWs);
  const [task, setTask] = useState(
    "Inspect this repository and summarize how `gpu_guard.py` and `configs/llama-swap.yaml` work together. Cite exact file paths and line numbers."
  );
  const [effort, setEffort] = useState<ReasoningEffort>("high");
  const [maxTurns, setMaxTurns] = useState(8);
  const [allowWrite, setAllowWrite] = useState(false);
  const [allowExec, setAllowExec] = useState(false);

  const [running, setRunning] = useState(false);
  const [runId, setRunId] = useState<string | null>(null);
  const [timeline, setTimeline] = useState<TimelineItem[]>([]);
  const [finalResult, setFinalResult] = useState<any>(null);
  const abortRef = useRef<AbortController | null>(null);

  async function handleRun() {
    if (!task.trim()) return;
    if (!status?.services.llama_swap.running) {
      onToast("llama-swap is stopped. Start serving in the top bar first.", "err");
      return;
    }

    setRunning(true);
    setTimeline([]);
    setFinalResult(null);
    setRunId(null);

    const ctrl = new AbortController();
    abortRef.current = ctrl;

    try {
      await postSSE(
        "/api/agent/run",
        {
          task: task.trim(),
          workspace: workspace.trim(),
          model: "qwen4-daily",
          reasoning_effort: effort,
          preserve_thinking: effort !== "off",
          allow_write: allowWrite,
          allow_exec: allowExec,
          max_turns: maxTurns,
        },
        (ev, data) => {
          if (ev === "run_id") {
            setRunId(data.run_id);
          } else if (ev === "agent_done") {
            setFinalResult(data.result);
          } else if (ev === "error") {
            onToast(data.message || "Agent run error", "err");
          } else {
            setTimeline((prev) => [
              ...prev,
              { id: `${Date.now()}_${Math.random()}`, type: ev, turn: data.turn, data },
            ]);
          }
        },
        ctrl.signal
      );
    } catch (e: any) {
      if (e.name !== "AbortError") {
        onToast(e.message || "Agent stream failed", "err");
      }
    } finally {
      setRunning(false);
      abortRef.current = null;
    }
  }

  async function handleAbort() {
    if (runId) {
      try {
        await api.abortAgentRun(runId);
      } catch {
        /* ignore */
      }
    }
    abortRef.current?.abort();
    onToast("Abort signal sent to coding agent", "ok");
  }

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 h-[calc(100vh-106px)]">
      {/* Left Config Panel */}
      <div className="lg:col-span-4 rounded-xl border border-slate-800/90 bg-[#111622] p-4 flex flex-col gap-4 overflow-y-auto">
        <div>
          <div className="text-sm font-semibold text-white flex items-center gap-2">
            <Terminal className="w-4 h-4 text-sky-400" /> Coding Agent Studio
          </div>
          <p className="text-xs text-slate-400 mt-1">
            Runs Qwen4 in a workspace-confined tool loop with live{" "}
            <code className="text-violet-300">preserve_thinking</code>. Secret{" "}
            <code className="text-amber-300">.env</code> files and path traversal are always blocked.
          </p>
        </div>

        {/* Workspace Picker */}
        <div>
          <label className="block text-[11px] font-semibold uppercase tracking-wider text-slate-400 mb-1.5">
            Workspace Root
          </label>
          <div className="flex flex-wrap gap-1.5 mb-2">
            {(modelsInfo?.default_workspaces || [defaultWs]).map((ws) => (
              <button
                key={ws}
                type="button"
                onClick={() => setWorkspace(ws)}
                className={`inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-mono cursor-pointer border ${
                  workspace === ws
                    ? "bg-sky-500/20 border-sky-500/40 text-sky-200"
                    : "bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200"
                }`}
              >
                <FolderOpen className="w-3 h-3" /> {ws.split("/").pop()}
              </button>
            ))}
          </div>
          <input
            type="text"
            value={workspace}
            onChange={(e) => setWorkspace(e.target.value)}
            className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs font-mono text-slate-200 focus:outline-none focus:border-sky-500"
          />
        </div>

        {/* Safety Toggles */}
        <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-3 space-y-2.5">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
            {allowWrite || allowExec ? (
              <ShieldAlert className="w-4 h-4 text-amber-400" />
            ) : (
              <Shield className="w-4 h-4 text-emerald-400" />
            )}
            Tool Permissions ({allowWrite || allowExec ? "Elevated" : "Read-Only Audit"})
          </div>

          <label className="flex items-center justify-between text-xs text-slate-300 cursor-pointer">
            <span>
              Allow <code className="text-amber-300">edit_file</code> (in-place edits)
            </span>
            <input
              type="checkbox"
              checked={allowWrite}
              onChange={(e) => setAllowWrite(e.target.checked)}
              className="accent-amber-500"
            />
          </label>
          <label className="flex items-center justify-between text-xs text-slate-300 cursor-pointer">
            <span>
              Allow <code className="text-amber-300">run_pytest</code> (local test runner)
            </span>
            <input
              type="checkbox"
              checked={allowExec}
              onChange={(e) => setAllowExec(e.target.checked)}
              className="accent-amber-500"
            />
          </label>
        </div>

        {/* Reasoning Effort & Max Turns */}
        <div className="grid grid-cols-2 gap-3">
          <div>
            <label className="block text-[11px] text-slate-400 mb-1">Reasoning Effort</label>
            <select
              value={effort}
              onChange={(e) => setEffort(e.target.value as ReasoningEffort)}
              className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2 py-1.5 text-xs font-mono text-slate-200"
            >
              <option value="low">low (fast)</option>
              <option value="high">high (default)</option>
              <option value="xhigh">xhigh (deep)</option>
              <option value="off">off</option>
            </select>
          </div>
          <div>
            <label className="block text-[11px] text-slate-400 mb-1">Max Turns ({maxTurns})</label>
            <input
              type="range"
              min={2}
              max={15}
              value={maxTurns}
              onChange={(e) => setMaxTurns(parseInt(e.target.value, 10))}
              className="w-full accent-sky-400 mt-2"
            />
          </div>
        </div>

        {/* Task Box */}
        <div className="flex-1 flex flex-col">
          <label className="block text-[11px] font-semibold uppercase tracking-wider text-slate-400 mb-1.5">
            Coding Task
          </label>
          <textarea
            rows={5}
            value={task}
            onChange={(e) => setTask(e.target.value)}
            placeholder="Describe what to inspect, debug, refactor, or verify..."
            className="w-full flex-1 bg-slate-900 border border-slate-700 rounded-lg p-2.5 text-xs text-slate-100 focus:outline-none focus:border-sky-500"
          />
        </div>

        {running ? (
          <button
            type="button"
            onClick={handleAbort}
            className="w-full py-2.5 rounded-lg bg-rose-500/20 border border-rose-500/40 text-rose-200 hover:bg-rose-500/30 text-xs font-bold flex items-center justify-center gap-2 cursor-pointer"
          >
            <Square className="w-3.5 h-3.5 fill-current" /> Abort Agent Loop
          </button>
        ) : (
          <button
            type="button"
            onClick={handleRun}
            className="w-full py-2.5 rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 text-xs font-bold flex items-center justify-center gap-2 cursor-pointer transition"
          >
            <Play className="w-3.5 h-3.5 fill-current" /> Run Coding Agent
          </button>
        )}
      </div>

      {/* Right Live Execution Timeline */}
      <div className="lg:col-span-8 rounded-xl border border-slate-800/90 bg-[#111622] flex flex-col overflow-hidden">
        <div className="px-4 py-2.5 border-b border-slate-800 bg-[#0e1320] flex items-center justify-between">
          <span className="text-xs font-semibold text-slate-200">Live Agent Execution Timeline</span>
          {finalResult && (
            <div className="flex items-center gap-2 text-[11px] font-mono">
              <span className="text-emerald-300">
                {finalResult.mean_decode_tok_per_s ?? "n/a"} tok/s
              </span>
              <span className="text-slate-400">{finalResult.total_latency_s}s</span>
              <span className="text-violet-300">
                {finalResult.preserved_thinking_turns} preserved-think turns
              </span>
            </div>
          )}
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-3">
          {timeline.length === 0 && !running && !finalResult && (
            <div className="h-full flex items-center justify-center text-xs text-slate-500">
              Configure a workspace & task on the left, then click Run Coding Agent to watch tool calls stream live.
            </div>
          )}

          {timeline.map((item) => {
            if (item.type === "turn_start") {
              return (
                <div
                  key={item.id}
                  className="flex items-center gap-2 text-[11px] font-mono text-slate-400 pt-1"
                >
                  <div className="h-px flex-1 bg-slate-800" />
                  <span>
                    Turn {item.data.turn} / {item.data.max_turns}
                  </span>
                  <div className="h-px flex-1 bg-slate-800" />
                </div>
              );
            }
            if (item.type === "turn_response") {
              return (
                <div key={item.id} className="space-y-2">
                  {item.data.reasoning_content && (
                    <ThinkingBlock
                      content={item.data.reasoning_content}
                      preservedBadge={item.data.preserved_thinking}
                    />
                  )}
                  <div className="text-[11px] font-mono text-slate-500">
                    {item.data.telemetry?.completion_tokens} tok ·{" "}
                    {item.data.telemetry?.latency_s}s ·{" "}
                    <span className="text-emerald-400">
                      {item.data.telemetry?.decode_tok_per_s} tok/s
                    </span>{" "}
                    · {item.data.n_tool_calls} tool call(s)
                  </div>
                </div>
              );
            }
            if (item.type === "tool_call") {
              return (
                <div
                  key={item.id}
                  className="rounded-lg border border-sky-500/30 bg-sky-950/20 px-3 py-2 text-xs"
                >
                  <div className="flex items-center gap-1.5 font-mono text-sky-300 font-semibold">
                    <Wrench className="w-3.5 h-3.5" />
                    {item.data.tool_name}
                  </div>
                  <pre className="mt-1 text-[11px] font-mono text-slate-300 overflow-x-auto">
                    {JSON.stringify(item.data.arguments, null, 2)}
                  </pre>
                </div>
              );
            }
            if (item.type === "tool_result") {
              return (
                <details
                  key={item.id}
                  className={`rounded-lg border px-3 py-2 text-xs ${
                    item.data.ok
                      ? "border-emerald-500/25 bg-emerald-950/15"
                      : "border-rose-500/30 bg-rose-950/20"
                  }`}
                >
                  <summary className="cursor-pointer flex items-center gap-1.5 font-mono">
                    {item.data.ok ? (
                      <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                    ) : (
                      <XCircle className="w-3.5 h-3.5 text-rose-400" />
                    )}
                    <span className="text-slate-200">{item.data.tool_name} output</span>
                    <span className="text-slate-500 text-[11px] ml-auto">
                      {(item.data.output || "").length} chars
                    </span>
                  </summary>
                  <pre className="mt-2 pt-2 border-t border-slate-800 text-[11px] font-mono text-slate-300 whitespace-pre-wrap max-h-56 overflow-y-auto">
                    {item.data.output}
                  </pre>
                </details>
              );
            }
            return null;
          })}

          {running && (
            <div className="text-xs font-mono text-sky-300 animate-pulse py-2">
              Agent working...
            </div>
          )}

          {finalResult && (
            <div className="rounded-xl border border-emerald-500/35 bg-[#131b2b] p-4 mt-2">
              <div className="text-xs font-bold uppercase tracking-wider text-emerald-400 mb-2">
                Final Cited Answer
              </div>
              <MarkdownView content={finalResult.final_answer} />
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
