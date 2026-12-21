import { useState } from "react";
import { Brain, ChevronDown, ChevronRight } from "lucide-react";

interface ThinkingBlockProps {
  content: string;
  streaming?: boolean;
  defaultOpen?: boolean;
  preservedBadge?: boolean;
}

export function ThinkingBlock({
  content,
  streaming = false,
  defaultOpen = false,
  preservedBadge = false,
}: ThinkingBlockProps) {
  const [open, setOpen] = useState(defaultOpen || streaming);
  if (!content && !streaming) return null;

  return (
    <div className="mb-2.5 rounded-lg border border-violet-500/25 bg-violet-950/20 overflow-hidden">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="w-full flex items-center gap-2 px-3 py-1.5 text-xs text-violet-300 hover:bg-violet-500/10 transition cursor-pointer"
      >
        {open ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
        <Brain className={`w-3.5 h-3.5 ${streaming ? "animate-pulse text-amber-400" : "text-violet-400"}`} />
        <span className="font-medium">{streaming ? "Thinking live..." : "Thinking Trace"}</span>
        <span className="text-[11px] font-mono text-violet-400/80 ml-1">
          {content.length.toLocaleString()} chars
        </span>
        {preservedBadge && (
          <span className="ml-auto text-[10px] px-1.5 py-0.5 rounded bg-violet-500/20 text-violet-200 border border-violet-500/30">
            preserve_thinking
          </span>
        )}
      </button>
      {open && (
        <div className="px-3 py-2 border-t border-violet-500/20 text-xs font-mono text-violet-100/80 whitespace-pre-wrap max-h-64 overflow-y-auto leading-relaxed">
          {content || "..."}
        </div>
      )}
    </div>
  );
}
