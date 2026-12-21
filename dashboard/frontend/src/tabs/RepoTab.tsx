import { useEffect, useMemo, useState } from "react";
import {
  Check,
  FileCode2,
  FolderSearch,
  GitPullRequest,
  Loader2,
  RefreshCw,
  Search,
  Sparkles,
} from "lucide-react";
import {
  api,
  ReasoningEffort,
  RefactorPlan,
  RepoFileEntry,
  SystemModelsInfo,
  SystemStatus,
  Telemetry,
} from "../api/client";
import { DiffView } from "../components/DiffView";
import { MarkdownView } from "../components/MarkdownView";

interface RepoTabProps {
  status: SystemStatus | null;
  modelsInfo: SystemModelsInfo | null;
  onToast: (msg: string, tone?: "ok" | "err") => void;
}

export function RepoTab({ status, modelsInfo, onToast }: RepoTabProps) {
  const defaultWs = modelsInfo?.default_workspaces?.[0] || "/home/xiaodong/workspace/llm";
  const [workspace, setWorkspace] = useState(defaultWs);
  const [files, setFiles] = useState<RepoFileEntry[]>([]);
  const [filter, setFilter] = useState("");
  const [selected, setSelected] = useState<Set<string>>(
    new Set(["configs/sampling.yaml", "configs/llama-swap.yaml", "integration/qwen4_client/config.py"])
  );

  const [mode, setMode] = useState<"qa" | "refactor">("qa");
  const [model, setModel] = useState("qwen4-daily");
  const [effort, setEffort] = useState<ReasoningEffort>("high");
  const [prompt, setPrompt] = useState(
    "Explain how SamplingPreset and llama-swap.yaml interact across qwen4-daily, qwen4-vision, and qwen4-max. Cite exact files and line numbers."
  );

  const [busy, setBusy] = useState(false);
  const [applying, setApplying] = useState(false);
  const [qaAnswer, setQaAnswer] = useState<string | null>(null);
  const [refactorPlan, setRefactorPlan] = useState<RefactorPlan | null>(null);
  const [diffs, setDiffs] = useState<string[]>([]);
  const [telemetry, setTelemetry] = useState<Telemetry | null>(null);

  async function loadTree(ws = workspace) {
    try {
      const res = await api.getRepoTree(ws);
      setFiles(res.files);
      const valid = new Set(res.files.map((f) => f.path));
      setSelected((prev) => new Set([...prev].filter((p) => valid.has(p))));
    } catch (e: any) {
      onToast(e.message || "Failed to load repository files", "err");
    }
  }

  useEffect(() => {
    loadTree(workspace);
  }, []);

  const filteredFiles = useMemo(() => {
    const q = filter.trim().toLowerCase();
    return q ? files.filter((f) => f.path.toLowerCase().includes(q)) : files;
  }, [files, filter]);

  const tokenBudget = model === "qwen4-max" ? 60000 : 24000;
  const packedTokens = useMemo(
    () => files.filter((f) => selected.has(f.path)).reduce((acc, f) => acc + f.approx_tokens, 0),
    [files, selected]
  );

  function toggleFile(path: string) {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(path)) next.delete(path);
      else next.add(path);
      return next;
    });
  }

  async function handleRun() {
    if (selected.size === 0) {
      onToast("Select at least one file from the tree first.", "err");
      return;
    }
    if (!status?.services.llama_swap.running) {
      onToast("llama-swap is stopped. Start serving in the top bar first.", "err");
      return;
    }

    setBusy(true);
    setQaAnswer(null);
    setRefactorPlan(null);
    setDiffs([]);
    setTelemetry(null);

    const paths = Array.from(selected);
    const maxChars = tokenBudget * 4;
    try {
      if (mode === "qa") {
        const res = await api.repoQA({
          workspace,
          paths,
          prompt,
          model,
          effort,
          max_chars: maxChars,
        });
        setQaAnswer(res.answer);
        setTelemetry(res.telemetry);
      } else {
        const res = await api.repoRefactorPlan({
          workspace,
          paths,
          instruction: prompt,
          model,
          effort,
          max_chars: maxChars,
        });
        setRefactorPlan(res.plan);
        setDiffs(res.diffs);
        setTelemetry(res.telemetry);
      }
    } catch (e: any) {
      onToast(e.message || "Request failed", "err");
    } finally {
      setBusy(false);
    }
  }

  async function handleApplyPlan() {
    if (!refactorPlan || refactorPlan.edits.length === 0) return;
    setApplying(true);
    try {
      const res = await api.repoRefactorApply(workspace, refactorPlan.edits);
      if (res.ok) {
        onToast(`Applied ${refactorPlan.edits.length} edit(s) cleanly to ${workspace}`, "ok");
      } else {
        onToast("Some edits could not be applied; check target snippets.", "err");
      }
    } catch (e: any) {
      onToast(e.message || "Apply failed", "err");
    } finally {
      setApplying(false);
    }
  }

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 h-[calc(100vh-106px)]">
      {/* Left File Picker */}
      <div className="lg:col-span-4 rounded-xl border border-slate-800/90 bg-[#111622] flex flex-col overflow-hidden">
        <div className="p-3 border-b border-slate-800 space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-300 flex items-center gap-1.5">
              <FolderSearch className="w-3.5 h-3.5 text-sky-400" /> Context Files
            </span>
            <button
              type="button"
              onClick={() => loadTree(workspace)}
              className="p-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 cursor-pointer"
              title="Reload file tree"
            >
              <RefreshCw className="w-3.5 h-3.5" />
            </button>
          </div>
          <div className="flex gap-1.5">
            <input
              type="text"
              value={workspace}
              onChange={(e) => setWorkspace(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && loadTree(workspace)}
              className="flex-1 bg-slate-900 border border-slate-700 rounded-md px-2 py-1 text-[11px] font-mono text-slate-200"
            />
            <button
              type="button"
              onClick={() => loadTree(workspace)}
              className="px-2 py-1 rounded-md bg-slate-800 hover:bg-slate-700 text-[11px] text-slate-200 cursor-pointer"
            >
              Load
            </button>
          </div>
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-slate-500 absolute left-2.5 top-2" />
            <input
              type="text"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              placeholder="Filter paths (e.g. integration/, *.py)..."
              className="w-full bg-slate-900 border border-slate-800 rounded-md pl-8 pr-2 py-1 text-xs text-slate-200 focus:outline-none focus:border-sky-500"
            />
          </div>
          {/* Live Token Budget Meter */}
          <div className="pt-1">
            <div className="flex justify-between text-[11px] font-mono mb-1">
              <span className="text-slate-400">{selected.size} selected</span>
              <span className={packedTokens > tokenBudget ? "text-rose-400" : "text-sky-300"}>
                ~{packedTokens.toLocaleString()} / {tokenBudget.toLocaleString()} tok
              </span>
            </div>
            <div className="h-1.5 bg-slate-800 rounded-full overflow-hidden">
              <div
                className={`h-full transition-all ${
                  packedTokens > tokenBudget ? "bg-rose-500" : "bg-sky-400"
                }`}
                style={{ width: `${Math.min(100, (packedTokens / tokenBudget) * 100)}%` }}
              />
            </div>
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-2 space-y-0.5">
          {filteredFiles.map((f) => {
            const isSel = selected.has(f.path);
            return (
              <label
                key={f.path}
                className={`flex items-center justify-between gap-2 px-2 py-1.5 rounded-md text-xs cursor-pointer transition ${
                  isSel ? "bg-sky-500/15 text-sky-100" : "text-slate-300 hover:bg-slate-800/60"
                }`}
              >
                <div className="flex items-center gap-2 min-w-0">
                  <input
                    type="checkbox"
                    checked={isSel}
                    onChange={() => toggleFile(f.path)}
                    className="accent-sky-400"
                  />
                  <FileCode2 className="w-3.5 h-3.5 text-slate-500 shrink-0" />
                  <span className="truncate font-mono text-[11px]">{f.path}</span>
                </div>
                <span className="text-[10px] font-mono text-slate-500 shrink-0">
                  {f.approx_tokens}t
                </span>
              </label>
            );
          })}
        </div>
      </div>

      {/* Right Query / Refactor Workspace */}
      <div className="lg:col-span-8 rounded-xl border border-slate-800/90 bg-[#111622] flex flex-col overflow-hidden">
        <div className="p-3.5 border-b border-slate-800 bg-[#0e1320] space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center bg-slate-900 border border-slate-800 rounded-lg p-0.5">
              <button
                type="button"
                onClick={() => setMode("qa")}
                className={`px-3 py-1 rounded-md text-xs font-semibold cursor-pointer flex items-center gap-1.5 ${
                  mode === "qa"
                    ? "bg-sky-500/25 text-sky-200 border border-sky-500/40"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <Sparkles className="w-3.5 h-3.5" /> Multi-File Q&A
              </button>
              <button
                type="button"
                onClick={() => setMode("refactor")}
                className={`px-3 py-1 rounded-md text-xs font-semibold cursor-pointer flex items-center gap-1.5 ${
                  mode === "refactor"
                    ? "bg-emerald-500/25 text-emerald-200 border border-emerald-500/40"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <GitPullRequest className="w-3.5 h-3.5" /> Structured Diff Refactor
              </button>
            </div>

            <div className="flex items-center gap-2">
              <select
                value={model}
                onChange={(e) => setModel(e.target.value)}
                className="bg-slate-900 border border-slate-700 rounded-md px-2 py-1 text-xs font-mono text-slate-200"
              >
                <option value="qwen4-daily">qwen4-daily (64K)</option>
                <option value="qwen4-max">qwen4-max (128K)</option>
              </select>
              <select
                value={effort}
                onChange={(e) => setEffort(e.target.value as ReasoningEffort)}
                className="bg-slate-900 border border-slate-700 rounded-md px-2 py-1 text-xs font-mono text-slate-200"
              >
                <option value="low">effort: low</option>
                <option value="high">effort: high</option>
                <option value="xhigh">effort: xhigh</option>
              </select>
            </div>
          </div>

          <div className="flex gap-2">
            <textarea
              rows={2}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder={
                mode === "qa"
                  ? "Ask a cross-file architecture or debugging question..."
                  : "Describe the exact refactoring to generate as a Pydantic RefactorPlan + unified diff..."
              }
              className="flex-1 bg-slate-900 border border-slate-700 rounded-lg p-2.5 text-xs text-slate-100 focus:outline-none focus:border-sky-500"
            />
            <button
              type="button"
              disabled={busy}
              onClick={handleRun}
              className="px-4 rounded-lg bg-sky-500 hover:bg-sky-400 disabled:opacity-50 text-slate-950 text-xs font-bold flex items-center gap-1.5 cursor-pointer"
            >
              {busy ? <Loader2 className="w-4 h-4 animate-spin" /> : <Sparkles className="w-4 h-4" />}
              {mode === "qa" ? "Analyze" : "Plan Diff"}
            </button>
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-4">
          {telemetry && (
            <div className="flex flex-wrap gap-3 text-[11px] font-mono text-slate-400 bg-slate-900/80 border border-slate-800 rounded-lg px-3 py-1.5">
              <span className="text-sky-300">{telemetry.model}</span>
              <span>{telemetry.prompt_tokens} prompt tok</span>
              <span>{telemetry.completion_tokens} out tok</span>
              <span className="text-emerald-300 font-semibold">
                {telemetry.decode_tok_per_s} tok/s
              </span>
              <span>{telemetry.latency_s}s</span>
            </div>
          )}

          {qaAnswer && (
            <div className="rounded-xl border border-slate-800 bg-[#151b2b] p-4">
              <MarkdownView content={qaAnswer} />
            </div>
          )}

          {refactorPlan && (
            <div className="space-y-4">
              <div className="rounded-xl border border-emerald-500/30 bg-[#131c29] p-4 flex flex-wrap items-start justify-between gap-3">
                <div className="space-y-1.5 max-w-2xl">
                  <div className="text-xs font-bold uppercase tracking-wider text-emerald-400">
                    GBNF-Validated RefactorPlan
                  </div>
                  <p className="text-sm text-slate-100">{refactorPlan.summary}</p>
                  {refactorPlan.risks.length > 0 && (
                    <ul className="text-xs text-amber-300/90 list-disc pl-4 pt-1">
                      {refactorPlan.risks.map((r, i) => (
                        <li key={i}>{r}</li>
                      ))}
                    </ul>
                  )}
                </div>
                <button
                  type="button"
                  disabled={applying}
                  onClick={handleApplyPlan}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 text-xs font-bold cursor-pointer disabled:opacity-50"
                >
                  {applying ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Check className="w-3.5 h-3.5" />}
                  Apply {refactorPlan.edits.length} Edit(s)
                </button>
              </div>

              {refactorPlan.edits.map((ed, idx) => (
                <div key={idx} className="space-y-1.5">
                  <div className="text-xs font-mono text-sky-300 flex items-center justify-between">
                    <span>{ed.file_path}</span>
                    <span className="text-slate-400 font-sans">{ed.rationale}</span>
                  </div>
                  <DiffView diff={diffs[idx] || "# No diff preview available"} />
                </div>
              ))}
            </div>
          )}

          {!qaAnswer && !refactorPlan && !busy && (
            <div className="h-full flex items-center justify-center text-xs text-slate-500">
              Select files on the left and run Multi-File Q&A or a dry-run Structured Diff Refactor.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
