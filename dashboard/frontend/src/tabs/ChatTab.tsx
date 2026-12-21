import { useEffect, useRef, useState } from "react";
import {
  Download,
  ImagePlus,
  MessageSquarePlus,
  Send,
  Sliders,
  Square,
  Trash2,
  X,
} from "lucide-react";
import {
  api,
  ChatMessage,
  postSSE,
  ReasoningEffort,
  SessionSummary,
  SystemModelsInfo,
  SystemStatus,
} from "../api/client";
import { MarkdownView } from "../components/MarkdownView";
import { ThinkingBlock } from "../components/ThinkingBlock";

interface ChatTabProps {
  status: SystemStatus | null;
  modelsInfo: SystemModelsInfo | null;
  onToast: (msg: string, tone?: "ok" | "err") => void;
}

const EFFORTS: ReasoningEffort[] = ["off", "low", "high", "xhigh"];

export function ChatTab({ status, modelsInfo, onToast }: ChatTabProps) {
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [model, setModel] = useState("qwen4-daily");
  const [preset, setPreset] = useState("thinking_default");
  const [effort, setEffort] = useState<ReasoningEffort>("high");
  const [preserveThinking, setPreserveThinking] = useState(true);
  const [temperature, setTemperature] = useState<number>(1.0);
  const [maxTokens, setMaxTokens] = useState<number>(2048);
  const [systemPrompt, setSystemPrompt] = useState(
    "You are Qwen4-35B-A3B running locally. Be concise, accurate, and give production-ready code."
  );
  const [showSettings, setShowSettings] = useState(true);

  const [draft, setDraft] = useState("");
  const [attachedImage, setAttachedImage] = useState<string | null>(null);
  const [streaming, setStreaming] = useState(false);
  const [liveThinking, setLiveThinking] = useState("");
  const [liveContent, setLiveContent] = useState("");
  const abortRef = useRef<AbortController | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  async function refreshSessions(selectFirst = false) {
    try {
      const res = await api.listSessions();
      setSessions(res.sessions);
      if (selectFirst && res.sessions.length > 0 && !activeId) {
        loadSession(res.sessions[0].id);
      }
    } catch {
      /* ignore */
    }
  }

  useEffect(() => {
    refreshSessions(true);
  }, []);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  }, [messages, liveThinking, liveContent]);

  async function loadSession(id: string) {
    try {
      const doc = await api.getSession(id);
      setActiveId(doc.id);
      setMessages(doc.messages || []);
      setModel(doc.model || "qwen4-daily");
      setPreset(doc.preset || "thinking_default");
      setEffort((doc.reasoning_effort as ReasoningEffort) || "high");
      if (doc.system_prompt) setSystemPrompt(doc.system_prompt);
    } catch (e: any) {
      onToast(e.message, "err");
    }
  }

  async function newSession() {
    try {
      const doc = await api.createSession({
        title: "New Qwen4 Chat",
        model,
        preset,
        reasoning_effort: effort,
        system_prompt: systemPrompt,
      });
      setActiveId(doc.id);
      setMessages([]);
      await refreshSessions();
    } catch (e: any) {
      onToast(e.message, "err");
    }
  }

  async function handleDeleteSession(id: string) {
    try {
      await api.deleteSession(id);
      if (activeId === id) {
        setActiveId(null);
        setMessages([]);
      }
      await refreshSessions();
    } catch (e: any) {
      onToast(e.message, "err");
    }
  }

  function applyPreset(name: string) {
    setPreset(name);
    const sp = modelsInfo?.presets[name];
    if (sp) {
      setEffort(sp.reasoning_effort);
      setTemperature(sp.temperature);
      setPreserveThinking(sp.preserve_thinking);
    }
  }

  function handleEffortChange(eff: ReasoningEffort) {
    setEffort(eff);
    if (eff === "off") {
      setPreset("non_thinking");
      setPreserveThinking(false);
      setTemperature(0.7);
    } else {
      if (preset === "non_thinking") setPreset("thinking_default");
      setPreserveThinking(true);
    }
  }

  function readImageFile(file: File) {
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        setAttachedImage(reader.result);
        if (model === "qwen4-daily") setModel("qwen4-vision");
      }
    };
    reader.readAsDataURL(file);
  }

  async function handleSend() {
    const text = draft.trim();
    if (!text && !attachedImage) return;
    if (!status?.services.llama_swap.running) {
      onToast("llama-swap is stopped. Click 'Start llama-swap' in the top bar first.", "err");
      return;
    }

    let sid = activeId;
    if (!sid) {
      const created = await api.createSession({
        title: text.slice(0, 52) || "Vision Query",
        model,
        preset,
        reasoning_effort: effort,
        system_prompt: systemPrompt,
      });
      sid = created.id;
      setActiveId(sid);
    }

    const userMsg: ChatMessage = {
      role: "user",
      content: text,
      image_data_url: attachedImage,
    };
    const nextMsgs = [...messages, userMsg];
    setMessages(nextMsgs);
    setDraft("");
    setAttachedImage(null);
    setLiveThinking("");
    setLiveContent("");
    setStreaming(true);

    const ctrl = new AbortController();
    abortRef.current = ctrl;

    let accThink = "";
    let accContent = "";

    try {
      await postSSE(
        "/api/chat/stream",
        {
          session_id: sid,
          model,
          preset,
          reasoning_effort: effort,
          preserve_thinking: preserveThinking,
          temperature,
          max_tokens: maxTokens,
          system_prompt: systemPrompt,
          messages: nextMsgs.map((m) => ({
            role: m.role,
            content: m.content,
            reasoning_content: m.reasoning_content || "",
            image_data_url: m.image_data_url || null,
          })),
        },
        (ev, data) => {
          if (ev === "reasoning_delta") {
            accThink += data.delta || "";
            setLiveThinking(accThink);
          } else if (ev === "content_delta") {
            accContent += data.delta || "";
            setLiveContent(accContent);
          } else if (ev === "done") {
            setMessages((prev) => [
              ...prev,
              {
                role: "assistant",
                content: data.content || accContent,
                reasoning_content: data.reasoning_content || accThink,
                telemetry: data.telemetry,
              },
            ]);
            setLiveThinking("");
            setLiveContent("");
            refreshSessions();
          } else if (ev === "error") {
            onToast(data.message || "Chat streaming error", "err");
          }
        },
        ctrl.signal
      );
    } catch (e: any) {
      if (e.name !== "AbortError") {
        onToast(e.message || "Stream interrupted", "err");
      } else if (accContent || accThink) {
        setMessages((prev) => [
          ...prev,
          { role: "assistant", content: accContent + "\n\n_(aborted)_", reasoning_content: accThink },
        ]);
      }
    } finally {
      setStreaming(false);
      abortRef.current = null;
      setLiveThinking("");
      setLiveContent("");
    }
  }

  return (
    <div className="flex h-[calc(100vh-106px)] gap-3">
      {/* Left: Sessions List */}
      <aside className="w-60 shrink-0 hidden md:flex flex-col rounded-xl border border-slate-800/90 bg-[#111622] overflow-hidden">
        <div className="p-2.5 border-b border-slate-800 flex items-center justify-between">
          <span className="text-xs font-semibold text-slate-300 uppercase tracking-wider">
            Sessions
          </span>
          <button
            type="button"
            onClick={newSession}
            className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-sky-500/20 hover:bg-sky-500/30 text-sky-300 text-xs font-medium cursor-pointer"
          >
            <MessageSquarePlus className="w-3.5 h-3.5" /> New
          </button>
        </div>
        <div className="flex-1 overflow-y-auto p-1.5 space-y-1">
          {sessions.length === 0 && (
            <div className="text-xs text-slate-500 p-3 text-center">No saved chats yet.</div>
          )}
          {sessions.map((s) => (
            <div
              key={s.id}
              onClick={() => loadSession(s.id)}
              className={`group flex items-center justify-between gap-1.5 px-2.5 py-2 rounded-lg text-xs cursor-pointer transition ${
                activeId === s.id
                  ? "bg-sky-500/15 border border-sky-500/35 text-white"
                  : "text-slate-300 hover:bg-slate-800/70 border border-transparent"
              }`}
            >
              <div className="min-w-0">
                <div className="truncate font-medium">{s.title}</div>
                <div className="text-[10px] font-mono text-slate-500 mt-0.5">
                  {s.model} · {s.message_count} msgs
                </div>
              </div>
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  handleDeleteSession(s.id);
                }}
                className="opacity-0 group-hover:opacity-100 p-1 rounded hover:bg-rose-500/20 text-slate-400 hover:text-rose-300 cursor-pointer"
              >
                <Trash2 className="w-3 h-3" />
              </button>
            </div>
          ))}
        </div>
      </aside>

      {/* Center: Conversation Stream */}
      <div className="flex-1 flex flex-col rounded-xl border border-slate-800/90 bg-[#111622] overflow-hidden min-w-0">
        {/* Mini Toolbar */}
        <div className="px-3.5 py-2 border-b border-slate-800 flex items-center justify-between gap-2 bg-[#0e1320]">
          <div className="flex items-center gap-2 flex-wrap">
            <select
              value={model}
              onChange={(e) => setModel(e.target.value)}
              className="bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1 text-xs font-mono text-sky-300 focus:outline-none focus:border-sky-500"
            >
              <option value="qwen4-daily">qwen4-daily (64K · ~173 tok/s)</option>
              <option value="qwen4-vision">qwen4-vision (Multimodal + MTP)</option>
              <option value="qwen4-max">qwen4-max (128K · BF16 Engram)</option>
            </select>

            <div className="flex items-center bg-slate-900 border border-slate-800 rounded-lg p-0.5">
              {EFFORTS.map((ef) => (
                <button
                  key={ef}
                  type="button"
                  onClick={() => handleEffortChange(ef)}
                  className={`px-2 py-0.5 rounded-md text-[11px] font-mono transition cursor-pointer ${
                    effort === ef
                      ? ef === "off"
                        ? "bg-slate-700 text-white"
                        : "bg-violet-500/30 text-violet-200 border border-violet-500/40"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {ef}
                </button>
              ))}
            </div>
          </div>

          <div className="flex items-center gap-1.5">
            {activeId && (
              <a
                href={`/api/sessions/${activeId}/export`}
                download={`${activeId}.md`}
                className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs"
              >
                <Download className="w-3.5 h-3.5" /> Export
              </a>
            )}
            <button
              type="button"
              onClick={() => setShowSettings((v) => !v)}
              className={`inline-flex items-center gap-1 px-2 py-1 rounded-md text-xs cursor-pointer border ${
                showSettings
                  ? "bg-sky-500/20 border-sky-500/40 text-sky-200"
                  : "bg-slate-800 border-slate-700 text-slate-300"
              }`}
            >
              <Sliders className="w-3.5 h-3.5" /> Controls
            </button>
          </div>
        </div>

        {/* Messages */}
        <div ref={scrollRef} className="flex-1 overflow-y-auto p-4 space-y-4">
          {messages.length === 0 && !streaming && (
            <div className="h-full flex flex-col items-center justify-center text-center max-w-lg mx-auto">
              <div className="text-base font-semibold text-slate-200 mb-1">
                Ready to chat with Qwen4-35B-A3B locally
              </div>
              <p className="text-xs text-slate-400 mb-4 leading-relaxed">
                Switch reasoning effort (<code className="text-violet-300">off</code> →{" "}
                <code className="text-violet-300">xhigh</code>) live, paste or upload screenshots for{" "}
                <code className="text-sky-300">qwen4-vision</code>, and inspect exact TTFT & tok/s on every turn.
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 w-full">
                {[
                  "Write an async Python rate limiter using a token bucket with unit tests.",
                  "Explain why Qwen4 uses 30 Gated DeltaNet + 10 QSA layers.",
                  "Optimize a PostgreSQL query with GROUP BY + HAVING + window functions.",
                  "Compare UD-IQ4_XS + Q8_0 Engram vs BF16 Engram trade-offs.",
                ].map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    onClick={() => setDraft(prompt)}
                    className="text-left p-2.5 rounded-lg border border-slate-800 bg-slate-900/70 hover:border-sky-500/40 hover:bg-slate-800/70 text-xs text-slate-300 transition cursor-pointer"
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((m, idx) => (
            <div
              key={idx}
              className={`flex flex-col ${m.role === "user" ? "items-end" : "items-start"}`}
            >
              <div
                className={`max-w-[88%] rounded-xl px-4 py-3 ${
                  m.role === "user"
                    ? "bg-sky-600/20 border border-sky-500/35 text-slate-100"
                    : "bg-[#151b2b] border border-slate-800 text-slate-100 w-full"
                }`}
              >
                {m.image_data_url && (
                  <img
                    src={m.image_data_url}
                    alt="Uploaded attachment"
                    className="max-h-56 rounded-lg border border-slate-700 mb-2"
                  />
                )}
                {m.role === "assistant" && m.reasoning_content && (
                  <ThinkingBlock content={m.reasoning_content} preservedBadge={preserveThinking} />
                )}
                {m.role === "user" ? (
                  <div className="text-sm whitespace-pre-wrap">{m.content}</div>
                ) : (
                  <MarkdownView content={m.content} />
                )}
                {m.telemetry && (
                  <div className="mt-2.5 pt-2 border-t border-slate-800/80 flex flex-wrap gap-2 text-[11px] font-mono text-slate-400">
                    <span className="text-sky-300">{m.telemetry.model}</span>
                    <span>effort={m.telemetry.reasoning_effort}</span>
                    {m.telemetry.ttft_s !== null && <span>TTFT {m.telemetry.ttft_s}s</span>}
                    {m.telemetry.decode_tok_per_s !== null && (
                      <span className="text-emerald-300 font-semibold">
                        {m.telemetry.decode_tok_per_s} tok/s
                      </span>
                    )}
                    <span>
                      {m.telemetry.prompt_tokens} in / {m.telemetry.completion_tokens} out
                    </span>
                    <span>{m.telemetry.latency_s}s</span>
                  </div>
                )}
              </div>
            </div>
          ))}

          {streaming && (
            <div className="w-full max-w-[88%] rounded-xl px-4 py-3 bg-[#151b2b] border border-sky-500/40">
              {(liveThinking || effort !== "off") && (
                <ThinkingBlock content={liveThinking} streaming={!liveContent} defaultOpen />
              )}
              {liveContent ? (
                <MarkdownView content={liveContent} />
              ) : (
                <div className="text-xs font-mono text-slate-400 animate-pulse">
                  Generating with {model}...
                </div>
              )}
            </div>
          )}
        </div>

        {/* Composer */}
        <div
          className="p-3 border-t border-slate-800 bg-[#0e1320]"
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            const f = e.dataTransfer.files?.[0];
            if (f && f.type.startsWith("image/")) readImageFile(f);
          }}
        >
          {attachedImage && (
            <div className="mb-2 inline-flex items-center gap-2 p-1.5 rounded-lg bg-slate-900 border border-slate-700">
              <img src={attachedImage} alt="Preview" className="h-12 rounded" />
              <span className="text-[11px] font-mono text-sky-300">Auto-routing to qwen4-vision</span>
              <button
                type="button"
                onClick={() => setAttachedImage(null)}
                className="p-1 text-slate-400 hover:text-rose-300 cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          )}
          <div className="flex items-end gap-2">
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) readImageFile(f);
                e.target.value = "";
              }}
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              title="Attach image for qwen4-vision"
              className="p-2.5 rounded-lg bg-slate-900 border border-slate-700 hover:border-sky-500/50 text-slate-300 hover:text-sky-300 cursor-pointer"
            >
              <ImagePlus className="w-4 h-4" />
            </button>
            <textarea
              rows={2}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onPaste={(e) => {
                const item = Array.from(e.clipboardData.items).find((i) => i.type.startsWith("image/"));
                if (item) {
                  const f = item.getAsFile();
                  if (f) readImageFile(f);
                }
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  if (!streaming) handleSend();
                }
              }}
              placeholder="Ask Qwen4 anything... (Enter to send, Shift+Enter for newline, paste/drop images)"
              className="flex-1 resize-none rounded-lg bg-slate-900 border border-slate-700 px-3 py-2 text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-sky-500"
            />
            {streaming ? (
              <button
                type="button"
                onClick={() => abortRef.current?.abort()}
                className="px-3.5 py-2.5 rounded-lg bg-rose-500/20 border border-rose-500/40 text-rose-200 hover:bg-rose-500/30 text-xs font-semibold flex items-center gap-1.5 cursor-pointer"
              >
                <Square className="w-3.5 h-3.5 fill-current" /> Stop
              </button>
            ) : (
              <button
                type="button"
                onClick={handleSend}
                className="px-4 py-2.5 rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 text-xs font-bold flex items-center gap-1.5 cursor-pointer transition"
              >
                <Send className="w-3.5 h-3.5" /> Send
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Right: Qwen4 Sampling & Preset Sidebar */}
      {showSettings && (
        <aside className="w-72 shrink-0 hidden xl:flex flex-col rounded-xl border border-slate-800/90 bg-[#111622] p-3.5 space-y-4 overflow-y-auto">
          <div className="text-xs font-semibold text-slate-300 uppercase tracking-wider">
            Qwen4 Sampling Controls
          </div>

          <div>
            <label className="block text-[11px] text-slate-400 mb-1">Official Preset</label>
            <select
              value={preset}
              onChange={(e) => applyPreset(e.target.value)}
              className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs font-mono text-slate-200"
            >
              {Object.keys(modelsInfo?.presets || { thinking_default: 1, thinking_deep: 1, thinking_fast: 1, non_thinking: 1, deterministic_coding: 1 }).map((k) => (
                <option key={k} value={k}>
                  {k}
                </option>
              ))}
            </select>
            {modelsInfo?.presets[preset] && (
              <p className="text-[11px] text-slate-500 mt-1 leading-snug">
                {modelsInfo.presets[preset].description}
              </p>
            )}
          </div>

          <label className="flex items-center justify-between text-xs text-slate-300 cursor-pointer">
            <span>Preserve Thinking Across Turns</span>
            <input
              type="checkbox"
              checked={preserveThinking}
              disabled={effort === "off"}
              onChange={(e) => setPreserveThinking(e.target.checked)}
              className="accent-violet-500"
            />
          </label>

          <div>
            <div className="flex justify-between text-[11px] text-slate-400 mb-1">
              <span>Temperature</span>
              <span className="font-mono text-slate-200">{temperature.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0}
              max={1.5}
              step={0.05}
              value={temperature}
              onChange={(e) => setTemperature(parseFloat(e.target.value))}
              className="w-full accent-sky-400"
            />
          </div>

          <div>
            <div className="flex justify-between text-[11px] text-slate-400 mb-1">
              <span>Max Completion Tokens</span>
              <span className="font-mono text-slate-200">{maxTokens}</span>
            </div>
            <input
              type="range"
              min={256}
              max={8192}
              step={256}
              value={maxTokens}
              onChange={(e) => setMaxTokens(parseInt(e.target.value, 10))}
              className="w-full accent-sky-400"
            />
          </div>

          <div>
            <label className="block text-[11px] text-slate-400 mb-1">System Prompt</label>
            <textarea
              rows={5}
              value={systemPrompt}
              onChange={(e) => setSystemPrompt(e.target.value)}
              className="w-full bg-slate-900 border border-slate-700 rounded-lg p-2 text-xs text-slate-200 focus:outline-none focus:border-sky-500"
            />
          </div>
        </aside>
      )}
    </div>
  );
}
