import { BookOpen, X } from "lucide-react";
import React from "react";
import type { SOPDetail } from "../types";

interface SopDrawerProps {
  sop: SOPDetail | null;
  highlightedSection: string | null;
  onClose: () => void;
}

export const SopDrawer: React.FC<SopDrawerProps> = ({
  sop,
  highlightedSection,
  onClose,
}) => {
  if (!sop) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-black/65 backdrop-blur-xs"
      role="dialog"
      aria-modal="true"
      aria-label={`Procedimento ${sop.doc_id}`}
    >
      <div className="flex h-full w-full max-w-xl flex-col border-l border-[#1e3a52] bg-[#0b1722] p-5 shadow-2xl">
        <div className="flex items-start justify-between border-b border-[#1a3348] pb-3.5">
          <div className="flex items-center gap-2.5">
            <div className="rounded-lg bg-teal-500/15 p-2 text-teal-300">
              <BookOpen className="h-5 w-5" />
            </div>
            <div>
              <span className="text-xs font-mono font-semibold text-teal-300">
                {sop.doc_id} · {sop.domain}
              </span>
              <h2 className="text-base font-semibold text-slate-100">
                {sop.source_file.replace(".md", "")}
              </h2>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
            aria-label="Fechar SOP"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="mt-4 flex-1 space-y-3 overflow-y-auto pr-1">
          {sop.clauses.map((cl) => {
            const isTarget = cl.section === highlightedSection;
            return (
              <div
                key={cl.section}
                className={`rounded-xl border p-3.5 transition ${
                  isTarget
                    ? "border-teal-400 bg-teal-950/35 ring-1 ring-teal-400/50"
                    : "border-[#183044] bg-[#0f1f2e]"
                }`}
              >
                <div className="mb-1 flex items-center justify-between">
                  <span className="rounded bg-slate-800 px-2 py-0.5 text-xs font-mono font-semibold text-cyan-300">
                    {sop.doc_id} {cl.section}
                  </span>
                  <span className="text-[11px] font-medium text-slate-400">
                    {cl.section_title}
                  </span>
                </div>
                <p className="text-sm leading-relaxed text-slate-200">
                  {cl.excerpt}
                </p>
                {cl.primary_tags.length > 0 && (
                  <div className="mt-2 flex flex-wrap gap-1.5">
                    {cl.primary_tags.map((tag) => (
                      <span
                        key={tag}
                        className="rounded bg-[#09131c] px-1.5 py-0.5 text-[10px] font-mono text-slate-400"
                      >
                        {tag}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
