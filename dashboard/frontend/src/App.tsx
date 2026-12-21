import { useCallback, useEffect, useState } from "react";
import {
  Bot,
  FolderGit2,
  MessageSquare,
  Microscope,
  ServerCog,
} from "lucide-react";
import { api, SystemModelsInfo, SystemStatus } from "./api/client";
import { TopBar } from "./components/TopBar";
import { AgentTab } from "./tabs/AgentTab";
import { ChatTab } from "./tabs/ChatTab";
import { InspectionTab } from "./tabs/InspectionTab";
import { RepoTab } from "./tabs/RepoTab";
import { SystemTab } from "./tabs/SystemTab";

type TabId = "chat" | "agent" | "repo" | "inspection" | "system";

const TABS: { id: TabId; label: string; icon: any }[] = [
  { id: "chat", label: "Chat & Vision", icon: MessageSquare },
  { id: "agent", label: "Coding Agent", icon: Bot },
  { id: "repo", label: "Repo Q&A & Diffs", icon: FolderGit2 },
  { id: "inspection", label: "Deep Inspection Lab", icon: Microscope },
  { id: "system", label: "Models & System", icon: ServerCog },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>("chat");
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [modelsInfo, setModelsInfo] = useState<SystemModelsInfo | null>(null);
  const [toast, setToast] = useState<{ msg: string; tone: "ok" | "err" } | null>(null);

  const showToast = useCallback((msg: string, tone: "ok" | "err" = "ok") => {
    setToast({ msg, tone });
    setTimeout(() => {
      setToast((cur) => (cur?.msg === msg ? null : cur));
    }, 4500);
  }, []);

  const refreshStatus = useCallback(async () => {
    try {
      const s = await api.getStatus();
      setStatus(s);
    } catch {
      /* ignore transient poll error */
    }
  }, []);

  useEffect(() => {
    refreshStatus();
    api.getModels().then(setModelsInfo).catch(() => {});
    const id = setInterval(refreshStatus, 2500);
    return () => clearInterval(id);
  }, [refreshStatus]);

  return (
    <div className="min-h-screen flex flex-col bg-[#0a0d14] text-slate-100">
      <TopBar
        status={status}
        modelsInfo={modelsInfo}
        onRefresh={refreshStatus}
        onToast={showToast}
      />

      {/* Primary Tab Strip */}
      <nav className="border-b border-slate-800/90 bg-[#0d111b] px-4 flex items-center gap-1 overflow-x-auto">
        {TABS.map((t) => {
          const Icon = t.icon;
          const active = activeTab === t.id;
          return (
            <button
              key={t.id}
              type="button"
              onClick={() => setActiveTab(t.id)}
              className={`inline-flex items-center gap-2 px-3.5 py-2.5 text-xs font-semibold border-b-2 transition whitespace-nowrap cursor-pointer ${
                active
                  ? "border-sky-400 text-sky-300 bg-sky-500/5"
                  : "border-transparent text-slate-400 hover:text-slate-200 hover:bg-slate-800/40"
              }`}
            >
              <Icon className="w-3.5 h-3.5" />
              {t.label}
            </button>
          );
        })}
      </nav>

      {/* Main Content */}
      <main className="flex-1 p-3.5 max-w-[1750px] w-full mx-auto">
        {activeTab === "chat" && (
          <ChatTab status={status} modelsInfo={modelsInfo} onToast={showToast} />
        )}
        {activeTab === "agent" && (
          <AgentTab status={status} modelsInfo={modelsInfo} onToast={showToast} />
        )}
        {activeTab === "repo" && (
          <RepoTab status={status} modelsInfo={modelsInfo} onToast={showToast} />
        )}
        {activeTab === "inspection" && (
          <InspectionTab
            status={status}
            onRefreshStatus={refreshStatus}
            onToast={showToast}
          />
        )}
        {activeTab === "system" && (
          <SystemTab
            status={status}
            modelsInfo={modelsInfo}
            onRefresh={refreshStatus}
            onToast={showToast}
          />
        )}
      </main>

      {/* Floating Toast */}
      {toast && (
        <div
          className={`fixed bottom-4 right-4 z-50 px-4 py-2.5 rounded-xl border text-xs font-medium shadow-2xl max-w-md ${
            toast.tone === "err"
              ? "bg-rose-950/95 border-rose-500/50 text-rose-100"
              : "bg-slate-900/95 border-emerald-500/50 text-emerald-100"
          }`}
        >
          {toast.msg}
        </div>
      )}
    </div>
  );
}
