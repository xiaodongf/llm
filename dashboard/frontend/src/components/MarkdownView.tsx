import { useEffect, useMemo, useRef } from "react";
import { Marked } from "marked";
import hljs from "highlight.js";

const marked = new Marked({
  gfm: true,
  breaks: false,
  renderer: {
    code({ text, lang }: { text: string; lang?: string }) {
      const valid = lang && hljs.getLanguage(lang) ? lang : undefined;
      const highlighted = valid
        ? hljs.highlight(text, { language: valid }).value
        : hljs.highlightAuto(text).value;
      const langLabel = valid || "code";
      return `<div class="code-wrap relative group my-2.5">
        <div class="flex items-center justify-between px-3 py-1 bg-[#141c2d] border border-b-0 border-slate-800 rounded-t-lg text-[11px] font-mono text-slate-400">
          <span>${langLabel}</span>
          <button type="button" data-copy-code class="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 transition cursor-pointer">Copy</button>
        </div>
        <pre class="!mt-0 !rounded-t-none !border-t-0"><code class="hljs language-${langLabel}">${highlighted}</code></pre>
      </div>`;
    },
  },
});

interface MarkdownViewProps {
  content: string;
  className?: string;
}

export function MarkdownView({ content, className = "" }: MarkdownViewProps) {
  const ref = useRef<HTMLDivElement>(null);
  const html = useMemo(() => marked.parse(content || "") as string, [content]);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const handler = (e: MouseEvent) => {
      const btn = (e.target as HTMLElement).closest("[data-copy-code]") as HTMLButtonElement | null;
      if (!btn) return;
      const code = btn.closest(".code-wrap")?.querySelector("pre code")?.textContent || "";
      navigator.clipboard?.writeText(code).then(() => {
        const orig = btn.textContent;
        btn.textContent = "Copied!";
        setTimeout(() => {
          btn.textContent = orig;
        }, 1200);
      });
    };
    el.addEventListener("click", handler);
    return () => el.removeEventListener("click", handler);
  }, [html]);

  return <div ref={ref} className={`md-prose text-sm text-slate-200 ${className}`} dangerouslySetInnerHTML={{ __html: html }} />;
}
