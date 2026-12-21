interface DiffViewProps {
  diff: string;
}

export function DiffView({ diff }: DiffViewProps) {
  const lines = (diff || "").split("\n");
  return (
    <div className="rounded-lg border border-slate-800 bg-[#0b101b] overflow-x-auto font-mono text-xs leading-relaxed">
      {lines.map((line, i) => {
        let cls = "text-slate-300 px-3 py-0.5";
        if (line.startsWith("+++") || line.startsWith("---")) {
          cls = "text-sky-300 bg-sky-950/30 px-3 py-0.5 font-semibold";
        } else if (line.startsWith("@@")) {
          cls = "text-violet-300 bg-violet-950/30 px-3 py-0.5";
        } else if (line.startsWith("+")) {
          cls = "text-emerald-300 bg-emerald-950/40 px-3 py-0.5";
        } else if (line.startsWith("-")) {
          cls = "text-rose-300 bg-rose-950/40 px-3 py-0.5";
        }
        return (
          <div key={i} className={`${cls} whitespace-pre`}>
            {line || " "}
          </div>
        );
      })}
    </div>
  );
}
