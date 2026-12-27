import { BookOpen, X } from "lucide-react";
import React, { useEffect, useRef } from "react";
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
  const targetRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (sop && targetRef.current) {
      targetRef.current.scrollIntoView({ behavior: "instant", block: "center" });
    }
  }, [sop, highlightedSection]);

  if (!sop) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-slate-900/40 backdrop-blur-xs"
      role="dialog"
      aria-modal="true"
      aria-label={`Procedimento ${sop.doc_id}`}
    >
      <div className="flex h-full w-full max-w-xl flex-col border-l border-slate-200 bg-white shadow-2xl">
        {/* Barra superior institucional */}
        <div className="h-1.5 w-full bg-gradient-to-r from-[#008542] via-[#FDC82F] to-[#006298]" />

        <div className="flex items-start justify-between border-b border-slate-200 px-5 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#008542] text-white shadow-xs">
              <BookOpen className="h-5 w-5" />
            </div>
            <div>
              <span className="text-xs font-mono font-bold text-[#008542]">
                {sop.doc_id} · {sop.domain}
              </span>
              <h2 className="text-base font-bold text-slate-900">
                {sop.source_file.replace(".md", "")}
              </h2>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-xl border border-slate-200 bg-slate-50 p-1.5 text-slate-600 hover:bg-slate-100 hover:text-slate-900"
            aria-label="Fechar SOP"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="flex-1 space-y-3 overflow-y-auto p-5">
          {sop.clauses.map((cl) => {
            const isTarget = cl.section === highlightedSection;
            return (
              <div
                key={cl.section}
                ref={isTarget ? targetRef : null}
                className={`rounded-2xl border p-3.5 transition ${
                  isTarget
                    ? "border-[#008542] bg-[#E8F5EE] ring-2 ring-[#FDC82F]/70"
                    : "border-slate-200 bg-[#F8FAFC]"
                }`}
              >
                <div className="mb-1.5 flex items-center justify-between">
                  <span className="rounded-lg border border-[#A7DFC1] bg-white px-2 py-0.5 text-xs font-mono font-bold text-[#008542]">
                    {sop.doc_id} {cl.section}
                  </span>
                  <span className="text-[11px] font-semibold text-slate-500">
                    {cl.section_title}
                  </span>
                </div>
                <p className="text-sm leading-relaxed text-slate-800">
                  {cl.excerpt
                    .replace(/\$\\Delta P\$/g, "ΔP")
                    .replace(/\$\\sigma\^2\s*=\s*0\$/g, "σ² = 0")
                    .replace(/\*/g, "")
                    .replace(/`/g, "")}
                </p>
                {cl.primary_tags.length > 0 && (
                  <div className="mt-2 flex flex-wrap gap-1.5">
                    {cl.primary_tags.map((tag) => (
                      <span
                        key={tag}
                        className="rounded-md border border-slate-200 bg-white px-1.5 py-0.5 text-[10px] font-mono font-semibold text-[#006298]"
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
