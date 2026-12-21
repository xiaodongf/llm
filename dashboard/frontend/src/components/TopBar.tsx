import { useState } from "react";
import {
  Activity,
  AlertTriangle,
  Cpu,
  ExternalLink,
  HardDrive,
  Loader2,
  Play,
  Square,
  Zap,
} from "lucide-react";
import { api, SystemModelsInfo, SystemStatus } from "../api/client";

interface TopBarProps {
  status: SystemStatus | null;
  modelsInfo: SystemModelsInfo | null;
  onRefresh: () => void;
  onToast: (msg: string, tone?: "ok" | "err") => void;
}

export function TopBar({ status, modelsInfo, onRefresh, onToast }: TopBarProps) {
  const [busy, setBusy] = useState<string | null>(null);

  const swapRunning = status?.services.llama_swap.running ?? false;
  const loadedModel = status?.services.llama_swap.loaded_model ?? null;
  const vramPct = status
    ? Math.min(100, Math.round((status.gpu.used_mib / Math.max(1, status.gpu.total_mib)) * 100))
    : 0;
  const ramPct = status ? Math.round(status.ram.used_pct) : 0;

  async function handleServeToggle() {
    setBusy("serve");
    try {
      const res = swapRunning ? await api.stopServe() : await api.startServe();
      onToast(res.message, res.ok ? "ok" : "err");
      onRefresh();
    } catch (e: any) {
      onToast(e.message || "Operation failed", "err");
    } finally {
      setBusy(null);
    }
  }

  async function handleWarmup(modelId: string) {
    setBusy(`warm:${modelId}`);
    try {
      const res = await api.warmupModel(modelId);
      onToast(
        `Loaded ${res.model} (${res.latency_s}s, ${res.decode_tok_per_s ?? "n/a"} tok/s)`,
        "ok"
      );
      onRefresh();
    } catch (e: any) {
      onToast(e.message || `Warmup failed for ${modelId}`, "err");
    } finally {
      setBusy(null);
    }
  }

  return (
    <header className="sticky top-0 z-30 border-b border-slate-800/90 bg-[#0d111b]/95 backdrop-blur px-4 py-2.5">
      <div className="flex flex-wrap items-center gap-3 justify-between">
        {/* Brand + Active Status */}
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-sky-500 to-indigo-600 flex items-center justify-center shadow-lg shadow-sky-500/20">
              <Zap className="w-4 h-4 text-white" />
            </div>
            <div>
              <div className="text-sm font-bold tracking-tight text-white leading-none">
                Qwen4 Workbench
              </div>
              <div className="text-[11px] font-mono text-slate-400 mt-0.5">
                Qwen4-35B-A3B · RTX 5000 Ada
              </div>
            </div>
          </div>

          <div className="h-6 w-px bg-slate-800 hidden sm:block" />

          {/* Serve Toggle */}
          <button
            type="button"
            onClick={handleServeToggle}
            disabled={busy !== null}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition cursor-pointer disabled:opacity-50 ${
              swapRunning
                ? "bg-rose-500/15 text-rose-300 border border-rose-500/35 hover:bg-rose-500/25"
                : "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40 hover:bg-emerald-500/30"
            }`}
          >
            {busy === "serve" ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : swapRunning ? (
              <Square className="w-3 h-3 fill-current" />
            ) : (
              <Play className="w-3 h-3 fill-current" />
            )}
            {swapRunning ? "Stop Serving" : "Start llama-swap"}
          </button>

          {/* Profile Warmup Pills */}
          {swapRunning && (
            <div className="hidden lg:flex items-center gap-1 bg-slate-900/90 border border-slate-800 rounded-lg p-0.5">
              {(modelsInfo?.profiles || [
                { id: "qwen4-daily" },
                { id: "qwen4-vision" },
                { id: "qwen4-max" },
              ]).map((p) => {
                const active = loadedModel === p.id;
                const warming = busy === `warm:${p.id}`;
                return (
                  <button
                    key={p.id}
                    type="button"
                    disabled={busy !== null}
                    onClick={() => handleWarmup(p.id)}
                    title={`Warm up ${p.id}`}
                    className={`px-2 py-1 rounded-md text-[11px] font-mono transition cursor-pointer flex items-center gap-1 ${
                      active
                        ? "bg-sky-500/25 text-sky-200 border border-sky-500/40"
                        : "text-slate-400 hover:text-slate-200 hover:bg-slate-800/70"
                    }`}
                  >
                    {warming && <Loader2 className="w-3 h-3 animate-spin" />}
                    <span
                      className={`w-1.5 h-1.5 rounded-full ${
                        active ? "bg-emerald-400" : "bg-slate-600"
                      }`}
                    />
                    {p.id}
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {/* Live Hardware Gauges + Companion Links */}
        <div className="flex flex-wrap items-center gap-3 text-xs">
          {status && (
            <>
              {/* VRAM Gauge */}
              <div className="flex items-center gap-2 bg-slate-900/90 border border-slate-800 rounded-lg px-2.5 py-1.5">
                <Cpu className="w-3.5 h-3.5 text-sky-400 shrink-0" />
                <div className="w-28">
                  <div className="flex justify-between text-[10px] font-mono">
                    <span className="text-slate-400">VRAM</span>
                    <span className="text-slate-200">
                      {status.gpu.used_gb.toFixed(1)}/{status.gpu.total_gb.toFixed(0)}G
                    </span>
                  </div>
                  <div className="h-1.5 bg-slate-800 rounded-full overflow-hidden mt-0.5">
                    <div
                      className={`h-full transition-all ${
                        vramPct > 90 ? "bg-rose-500" : vramPct > 70 ? "bg-amber-400" : "bg-sky-400"
                      }`}
                      style={{ width: `${vramPct}%` }}
                    />
                  </div>
                </div>
                {status.gpu.temp_c !== null && (
                  <span className="text-[10px] font-mono text-slate-400 pl-1 border-l border-slate-800">
                    {status.gpu.temp_c}°C
                  </span>
                )}
              </div>

              {/* RAM Gauge */}
              <div className="hidden md:flex items-center gap-2 bg-slate-900/90 border border-slate-800 rounded-lg px-2.5 py-1.5">
                <HardDrive className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                <div className="w-24">
                  <div className="flex justify-between text-[10px] font-mono">
                    <span className="text-slate-400">RAM</span>
                    <span className="text-slate-200">
                      {status.ram.used_gib.toFixed(0)}/{status.ram.total_gib.toFixed(0)}G
                    </span>
                  </div>
                  <div className="h-1.5 bg-slate-800 rounded-full overflow-hidden mt-0.5">
                    <div
                      className="h-full bg-emerald-400 transition-all"
                      style={{ width: `${ramPct}%` }}
                    />
                  </div>
                </div>
              </div>

              {/* Swap Warning Pill */}
              {status.swap.tight_warning && (
                <div
                  title={`Tight swap: ${status.swap.free_mib} MiB free / ${status.swap.total_gib} GiB total`}
                  className="hidden xl:flex items-center gap-1 px-2 py-1 rounded-md bg-amber-500/10 border border-amber-500/30 text-amber-300 text-[11px] font-mono"
                >
                  <AlertTriangle className="w-3 h-3" />
                  Swap {status.swap.free_mib}M free
                </div>
              )}

              {/* Active Lab Job Indicator */}
              {status.active_job && (
                <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-indigo-500/20 border border-indigo-400/40 text-indigo-200 text-[11px] font-mono">
                  <Activity className="w-3 h-3 animate-pulse" />
                  {status.active_job.job_key}
                </div>
              )}
            </>
          )}

          {/* Companion Links */}
          <div className="flex items-center gap-1.5">
            {status?.services.open_webui.running && (
              <a
                href="http://127.0.0.1:3000"
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-slate-800/90 hover:bg-slate-700 text-slate-300 text-[11px] border border-slate-700"
              >
                Open WebUI <ExternalLink className="w-3 h-3" />
              </a>
            )}
            {status?.services.jupyter.running && (
              <a
                href="http://127.0.0.1:8888"
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-slate-800/90 hover:bg-slate-700 text-slate-300 text-[11px] border border-slate-700"
              >
                Jupyter <ExternalLink className="w-3 h-3" />
              </a>
            )}
          </div>
        </div>
      </div>
    </header>
  );
}
