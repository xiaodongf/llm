import { useEffect, useState } from "react";
import {
  CheckCircle2,
  Copy,
  Database,
  HardDrive,
  RefreshCw,
  Server,
  ShieldCheck,
  Terminal,
} from "lucide-react";
import { api, SystemModelsInfo, SystemStatus } from "../api/client";

interface SystemTabProps {
  status: SystemStatus | null;
  modelsInfo: SystemModelsInfo | null;
  onRefresh: () => void;
  onToast: (msg: string, tone?: "ok" | "err") => void;
}

const PYTHON_SNIPPET = `from integration.qwen4_client import Qwen4Client

client = Qwen4Client()  # http://127.0.0.1:8080/v1 (qwen4-daily)
resp = client.chat(
    [{"role": "user", "content": "Write a fast Python binary search."}],
    preset="deterministic_coding",
    reasoning_effort="high",
)
print(resp.content)
print(resp.telemetry)`;

export function SystemTab({ status, modelsInfo, onRefresh, onToast }: SystemTabProps) {
  const [logs, setLogs] = useState<string[]>([]);

  async function refreshLogs() {
    try {
      const r = await api.getSwapLogs(250);
      setLogs(r.lines);
    } catch {
      /* ignore */
    }
  }

  useEffect(() => {
    refreshLogs();
    const id = setInterval(refreshLogs, 3000);
    return () => clearInterval(id);
  }, []);

  async function handleCompanion(service: string, action: string) {
    try {
      const r = await api.toggleCompanion(service, action);
      onToast(r.message, r.ok ? "ok" : "err");
      setTimeout(onRefresh, 1200);
    } catch (e: any) {
      onToast(e.message, "err");
    }
  }

  return (
    <div className="space-y-4 pb-6">
      {/* Top Row: GPU Processes, Vault Disk & Isolation, Companion Services */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* Active GPU Processes */}
        <div className="rounded-xl border border-slate-800 bg-[#111622] p-4 space-y-3">
          <div className="text-xs font-bold uppercase tracking-wider text-slate-300 flex items-center gap-1.5">
            <Server className="w-4 h-4 text-sky-400" /> GPU Compute Processes
          </div>
          <div className="space-y-2">
            {(status?.gpu.processes || []).length === 0 && (
              <div className="text-xs text-slate-500">No active GPU compute processes.</div>
            )}
            {(status?.gpu.processes || []).map((p) => (
              <div
                key={p.pid}
                className="flex items-center justify-between text-xs bg-slate-900/70 border border-slate-800 rounded-lg px-2.5 py-2"
              >
                <div className="min-w-0">
                  <div className="font-mono text-slate-200 truncate">{p.name}</div>
                  <div className="text-[10px] font-mono text-slate-500">PID {p.pid}</div>
                </div>
                <div className="text-right shrink-0 ml-2">
                  <div className="font-mono text-sky-300 font-semibold">{p.used_mib} MiB</div>
                  <span
                    className={`text-[10px] px-1.5 py-0.5 rounded ${
                      p.is_llm
                        ? "bg-emerald-500/20 text-emerald-300"
                        : "bg-slate-800 text-slate-400"
                    }`}
                  >
                    {p.is_llm ? "managed LLM" : "external (protected)"}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Storage & Cache Isolation */}
        <div className="rounded-xl border border-slate-800 bg-[#111622] p-4 space-y-3">
          <div className="text-xs font-bold uppercase tracking-wider text-slate-300 flex items-center gap-1.5">
            <HardDrive className="w-4 h-4 text-emerald-400" /> Vault Storage & HF Isolation
          </div>
          {modelsInfo && (
            <div className="space-y-2.5 text-xs">
              {[modelsInfo.vault_disk, modelsInfo.root_disk].map((d) => (
                <div key={d.path} className="space-y-1">
                  <div className="flex justify-between font-mono text-[11px]">
                    <span className="text-slate-300">{d.path}</span>
                    <span className="text-slate-400">
                      {d.used_gb} / {d.total_gb} GB ({d.free_gb} GB free)
                    </span>
                  </div>
                  <div className="h-1.5 bg-slate-800 rounded-full overflow-hidden">
                    <div className="h-full bg-emerald-400" style={{ width: `${d.used_pct}%` }} />
                  </div>
                </div>
              ))}
              <div className="rounded-lg border border-emerald-500/30 bg-emerald-950/20 p-2.5 space-y-1">
                <div className="flex items-center gap-1.5 text-emerald-300 font-semibold">
                  <ShieldCheck className="w-4 h-4" />
                  Cache Isolated: {modelsInfo.hf_isolation.isolated ? "VERIFIED" : "CHECK"}
                </div>
                <div className="text-[11px] text-slate-400 font-mono">
                  Project HF_HOME: {modelsInfo.hf_isolation.project_hf_home}
                </div>
                <div className="text-[10px] text-slate-400">
                  Untouched in <code>~/.cache/huggingface/hub</code>:{" "}
                  {modelsInfo.hf_isolation.home_hf_untouched_models.length} models (chronos-2,
                  timesfm-2.5, Kronos)
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Companion UIs */}
        <div className="rounded-xl border border-slate-800 bg-[#111622] p-4 space-y-3">
          <div className="text-xs font-bold uppercase tracking-wider text-slate-300 flex items-center gap-1.5">
            <Database className="w-4 h-4 text-indigo-400" /> Companion Tools & SDK
          </div>
          <div className="space-y-2">
            {[
              { key: "open_webui", name: "Open WebUI (:3000)", info: status?.services.open_webui },
              { key: "jupyter", name: "JupyterLab (:8888)", info: status?.services.jupyter },
            ].map((svc) => (
              <div
                key={svc.key}
                className="flex items-center justify-between bg-slate-900/70 border border-slate-800 rounded-lg px-3 py-2 text-xs"
              >
                <div className="flex items-center gap-2">
                  <span
                    className={`w-2 h-2 rounded-full ${
                      svc.info?.running ? "bg-emerald-400" : "bg-slate-600"
                    }`}
                  />
                  <span className="text-slate-200 font-medium">{svc.name}</span>
                </div>
                <button
                  type="button"
                  onClick={() => handleCompanion(svc.key, svc.info?.running ? "stop" : "start")}
                  className="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-[11px] text-slate-200 cursor-pointer"
                >
                  {svc.info?.running ? "Stop" : "Launch"}
                </button>
              </div>
            ))}
          </div>

          <div className="pt-1">
            <div className="flex items-center justify-between text-[11px] text-slate-400 mb-1">
              <span>Python SDK Quick Snippet</span>
              <button
                type="button"
                onClick={() => {
                  navigator.clipboard?.writeText(PYTHON_SNIPPET);
                  onToast("Copied Python snippet", "ok");
                }}
                className="inline-flex items-center gap-1 text-sky-300 hover:text-sky-200 cursor-pointer"
              >
                <Copy className="w-3 h-3" /> Copy
              </button>
            </div>
            <pre className="p-2.5 rounded-lg bg-[#0b101b] border border-slate-800 text-[10px] font-mono text-slate-300 overflow-x-auto">
              {PYTHON_SNIPPET}
            </pre>
          </div>
        </div>
      </div>

      {/* Pinned Models Table */}
      <div className="rounded-xl border border-slate-800 bg-[#111622] p-4">
        <div className="text-xs font-bold uppercase tracking-wider text-slate-300 mb-3">
          SHA-Pinned Offline Model Vault (`configs/models.yaml`)
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400 font-mono text-[11px]">
                <th className="py-2 pr-4">Key</th>
                <th className="py-2 pr-4">Hugging Face Repo</th>
                <th className="py-2 pr-4">Pinned Commit SHA</th>
                <th className="py-2">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 font-mono text-[11px]">
              {(modelsInfo?.pinned_models || []).map((m) => (
                <tr key={m.key}>
                  <td className="py-2 pr-4 text-sky-300">{m.key}</td>
                  <td className="py-2 pr-4 text-slate-200">{m.repo_id}</td>
                  <td className="py-2 pr-4 text-slate-400">{m.revision}</td>
                  <td className="py-2">
                    <span className="inline-flex items-center gap-1 text-emerald-300">
                      <CheckCircle2 className="w-3.5 h-3.5" /> Cached Offline
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Live llama-swap Log Tail */}
      <div className="rounded-xl border border-slate-800 bg-[#0b101b] overflow-hidden">
        <div className="px-3.5 py-2 border-b border-slate-800 bg-[#111622] flex items-center justify-between text-xs">
          <span className="font-mono text-slate-300 flex items-center gap-1.5">
            <Terminal className="w-3.5 h-3.5 text-sky-400" /> llama-swap Live Log Tail
          </span>
          <button
            type="button"
            onClick={refreshLogs}
            className="inline-flex items-center gap-1 text-slate-400 hover:text-slate-200 cursor-pointer"
          >
            <RefreshCw className="w-3.5 h-3.5" /> Refresh
          </button>
        </div>
        <pre className="p-3.5 text-[11px] font-mono text-slate-300 max-h-64 overflow-y-auto whitespace-pre-wrap">
          {logs.length > 0
            ? logs.join("\n")
            : "No llama-swap logs captured by dashboard yet (click 'Start llama-swap' in the top bar)."}
        </pre>
      </div>
    </div>
  );
}
