export type ReasoningEffort = "off" | "low" | "high" | "xhigh";

export interface GpuProcess {
  pid: number;
  used_mib: number;
  used_gb: number;
  name: string;
  raw_name: string;
  is_llm: boolean;
}

export interface SystemStatus {
  timestamp_utc: string;
  gpu: {
    name: string;
    total_mib: number;
    used_mib: number;
    free_mib: number;
    total_gb: number;
    used_gb: number;
    free_gb: number;
    temp_c: number | null;
    util_pct: number | null;
    power_w: number | null;
    power_limit_w: number | null;
    processes: GpuProcess[];
  };
  ram: {
    total_gib: number;
    used_gib: number;
    available_gib: number;
    used_pct: number;
  };
  swap: {
    total_gib: number;
    used_gib: number;
    free_mib: number;
    tight_warning: boolean;
  };
  services: {
    llama_swap: {
      running: boolean;
      url: string;
      loaded_model: string | null;
      models: string[];
    };
    open_webui: { running: boolean; url: string };
    jupyter: { running: boolean; url: string };
  };
  active_job: {
    id: string;
    job_key: string;
    label: string;
    status: string;
    started_at: string;
  } | null;
}

export interface SamplingPreset {
  name: string;
  description: string;
  temperature: number;
  top_p: number;
  top_k: number;
  min_p: number;
  presence_penalty: number;
  repetition_penalty: number;
  reasoning_effort: ReasoningEffort;
  enable_thinking: boolean;
  preserve_thinking: boolean;
}

export interface ModelProfile {
  id: string;
  name: string;
  description: string;
  requires_vram_gb: number;
}

export interface LabJobSpec {
  label: string;
  cmd: string[];
  requires_stop_serving: boolean;
  min_vram_gb: number;
  description: string;
}

export interface SystemModelsInfo {
  vault_root: string;
  vault_disk: { path: string; total_gb: number; used_gb: number; free_gb: number; used_pct: number };
  root_disk: { path: string; total_gb: number; used_gb: number; free_gb: number; used_pct: number };
  profiles: ModelProfile[];
  pinned_models: { key: string; repo_id: string; revision: string; gated: boolean }[];
  hf_isolation: {
    project_hf_home: string;
    home_hf_untouched_models: string[];
    isolated: boolean;
  };
  presets: Record<string, SamplingPreset>;
  default_workspaces: string[];
  lab_jobs: Record<string, LabJobSpec>;
}

export interface Telemetry {
  model: string;
  preset: string;
  reasoning_effort: string;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  reasoning_chars: number;
  content_chars: number;
  latency_s: number;
  ttft_s: number | null;
  prompt_tok_per_s: number | null;
  decode_tok_per_s: number | null;
}

export interface ChatMessage {
  role: "user" | "assistant" | "system";
  content: string;
  reasoning_content?: string;
  image_data_url?: string | null;
  telemetry?: Telemetry;
}

export interface SessionSummary {
  id: string;
  title: string;
  model: string;
  preset: string;
  reasoning_effort: ReasoningEffort;
  message_count: number;
  updated_at: string;
}

export interface SessionDoc extends SessionSummary {
  system_prompt: string;
  messages: ChatMessage[];
}

export interface RepoFileEntry {
  path: string;
  size_bytes: number;
  approx_tokens: number;
}

export interface RefactorEdit {
  file_path: string;
  rationale: string;
  target_snippet: string;
  replacement_snippet: string;
}

export interface RefactorPlan {
  summary: string;
  affected_files: string[];
  risks: string[];
  edits: RefactorEdit[];
}

export interface InspectionCatalog {
  charts: { filename: string; label: string; phase: string; url: string; size_kb: number }[];
  reports: { filename: string; label: string; content: string }[];
  lab_jobs: Record<string, LabJobSpec>;
  recent_jobs: {
    id: string;
    job_key: string;
    label: string;
    status: string;
    started_at: string;
    ended_at: string | null;
    exit_code: number | null;
    log_lines: number;
  }[];
}

async function apiJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      detail = err.detail || err.message || detail;
    } catch {
      /* ignore */
    }
    throw new Error(detail);
  }
  return res.json();
}

export async function postSSE(
  url: string,
  body: unknown,
  onEvent: (event: string, data: any) => void,
  signal?: AbortSignal
): Promise<void> {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok || !res.body) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      msg = err.detail || err.message || msg;
    } catch {
      /* ignore */
    }
    throw new Error(msg);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split("\n\n");
    buffer = frames.pop() || "";
    for (const frame of frames) {
      if (!frame.trim()) continue;
      let ev = "message";
      const dataLines: string[] = [];
      for (const line of frame.split("\n")) {
        if (line.startsWith("event:")) ev = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
      }
      if (dataLines.length > 0) {
        try {
          onEvent(ev, JSON.parse(dataLines.join("\n")));
        } catch {
          onEvent(ev, { raw: dataLines.join("\n") });
        }
      }
    }
  }
}

export const api = {
  getStatus: () => apiJson<SystemStatus>("/api/system/status"),
  getModels: () => apiJson<SystemModelsInfo>("/api/system/models"),
  startServe: () => apiJson<{ ok: boolean; message: string }>("/api/system/serve/start", { method: "POST" }),
  stopServe: () => apiJson<{ ok: boolean; message: string }>("/api/system/serve/stop", { method: "POST" }),
  warmupModel: (model: string) =>
    apiJson<{ ok: boolean; model: string; latency_s: number; decode_tok_per_s: number }>("/api/system/warmup", {
      method: "POST",
      body: JSON.stringify({ model }),
    }),
  toggleCompanion: (service: string, action: string) =>
    apiJson<{ ok: boolean; message: string }>("/api/system/companion", {
      method: "POST",
      body: JSON.stringify({ service, action }),
    }),
  getSwapLogs: (tail = 250) => apiJson<{ lines: string[] }>(`/api/system/logs?tail=${tail}`),

  listSessions: () => apiJson<{ sessions: SessionSummary[] }>("/api/sessions"),
  createSession: (payload: Partial<SessionDoc>) =>
    apiJson<SessionDoc>("/api/sessions", { method: "POST", body: JSON.stringify(payload) }),
  getSession: (id: string) => apiJson<SessionDoc>(`/api/sessions/${id}`),
  renameSession: (id: string, title: string) =>
    apiJson<SessionDoc>(`/api/sessions/${id}`, { method: "PATCH", body: JSON.stringify({ title }) }),
  deleteSession: (id: string) => apiJson<{ ok: boolean }>(`/api/sessions/${id}`, { method: "DELETE" }),

  listAgentRuns: () => apiJson<{ runs: any[] }>("/api/agent/runs"),
  abortAgentRun: (runId: string) =>
    apiJson<{ ok: boolean; message: string }>(`/api/agent/abort/${runId}`, { method: "POST" }),

  getRepoTree: (workspace: string) =>
    apiJson<{ workspace: string; files: RepoFileEntry[] }>(
      `/api/repo/tree?workspace=${encodeURIComponent(workspace)}`
    ),
  repoQA: (payload: any) =>
    apiJson<{ answer: string; packed: any; telemetry: Telemetry }>("/api/repo/qa", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  repoRefactorPlan: (payload: any) =>
    apiJson<{ plan: RefactorPlan; diffs: string[]; packed: any; telemetry: Telemetry }>(
      "/api/repo/refactor/plan",
      { method: "POST", body: JSON.stringify(payload) }
    ),
  repoRefactorApply: (workspace: string, edits: RefactorEdit[]) =>
    apiJson<{ ok: boolean; results: any[] }>("/api/repo/refactor/apply", {
      method: "POST",
      body: JSON.stringify({ workspace, edits }),
    }),

  getInspectionCatalog: () => apiJson<InspectionCatalog>("/api/inspection/catalog"),
  runJob: (job_key: string, stop_serving_first = false) =>
    apiJson<{ ok: boolean; job_id?: string; needs_stop_serving?: boolean; message?: string }>(
      "/api/jobs/run",
      { method: "POST", body: JSON.stringify({ job_key, stop_serving_first }) }
    ),
  getJob: (jobId: string) =>
    apiJson<{
      id: string;
      job_key: string;
      label: string;
      status: string;
      exit_code: number | null;
      logs: string[];
    }>(`/api/jobs/${jobId}`),
  abortJob: (jobId: string) =>
    apiJson<{ ok: boolean; message: string }>(`/api/jobs/${jobId}/abort`, { method: "POST" }),
};
