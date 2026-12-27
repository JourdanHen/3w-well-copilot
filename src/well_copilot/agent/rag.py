"""Camada 3A — Hybrid RAG (`BM25 + Dense Vector` com Fusão RRF) sobre Procedimentos Operacionais (SOPs).

Implementa o padrão de produção documentado em `RAG Patterns`:
1. *Structure-Aware Chunking*: preserva frontmatter YAML (`doc_id`, `event_class`, `primary_tags`)
   e fatia seções `## N.` e cláusulas numeradas `- **N.M ...**` como identificadores canônicos `§N.M`.
2. *Contextual Retrieval*: prefixa metadados operacionais ao texto indexado sem poluir o `excerpt`.
3. *Hybrid Search*: combina `BM25Okapi` (exato para tags SCADA como `P-PDG`, `ESTADO-DHSV`, `§3.2`)
   e representação vetorial densa semântica (LSA `TF-IDF + TruncatedSVD` L2-normalizado por padrão,
   ou *embedder* externo plugável) fundidos por *Reciprocal Rank Fusion* (`RRF`, `k=60`).
4. Catálogo determinístico `(doc_id, section)` para auditoria zero-alucinação de citações.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

DEFAULT_SOPS_DIR = Path(__file__).resolve().parents[3] / "knowledge_base" / "sops"

_TOKEN_RE = re.compile(r"[a-z0-9à-ÿ§]+(?:-[a-z0-9à-ÿ]+)*", re.IGNORECASE)
_H2_RE = re.compile(r"^##\s+(\d+)\.\s+(.+)$")
_CLAUSE_RE = re.compile(r"^-\s+\*\*(\d+\.\d+)\b(.*)$")
_BRACKET_REF_RE = re.compile(r"\[SOP-\d+\s+§\d+(?:\.\d+)?\]\s*")


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


@dataclass(frozen=True)
class SOPChunk:
    chunk_id: str
    doc_id: str
    section: str               # ex.: "§3.2" ou "§2"
    section_title: str
    event_class: int | None
    event_key: str
    domain: str
    primary_tags: tuple[str, ...]
    excerpt: str               # texto limpo para citação auditável
    contextual_text: str       # texto enriquecido com contexto do documento para indexação
    source_file: str


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: SOPChunk
    rrf_score: float
    bm25_rank: int
    dense_rank: int


def parse_sop_markdown(path: Path) -> list[SOPChunk]:
    """Fatia um arquivo SOP `.md` em chunks estruturados por cláusula `§N.M` ou seção `§N`."""
    raw = path.read_text(encoding="utf-8")
    meta: dict[str, Any] = {}
    body = raw

    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) == 3:
            meta = yaml.safe_load(parts[1]) or {}
            body = parts[2]

    doc_id = str(meta.get("doc_id") or path.stem.split("-")[0] + "-" + path.stem.split("-")[1])
    raw_cls = meta.get("event_class")
    event_class = int(raw_cls) if raw_cls is not None else None
    event_key = str(meta.get("event_key") or "GENERAL")
    domain = str(meta.get("domain") or "Operations")
    primary_tags = tuple(str(t) for t in (meta.get("primary_tags") or []))

    doc_title = doc_id
    sections: list[tuple[str, str, list[str]]] = []
    curr_num: str | None = None
    curr_title = ""
    curr_lines: list[str] = []

    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("# ") and not line.startswith("## "):
            doc_title = line.lstrip("# ").strip()
            continue
        m_h2 = _H2_RE.match(line)
        if m_h2:
            if curr_num is not None:
                sections.append((curr_num, curr_title, curr_lines))
            curr_num = m_h2.group(1)
            curr_title = m_h2.group(2).strip()
            curr_lines = []
        elif curr_num is not None:
            curr_lines.append(line)

    if curr_num is not None:
        sections.append((curr_num, curr_title, curr_lines))

    chunks: list[SOPChunk] = []
    tags_str = ", ".join(primary_tags)

    for sec_num, sec_title, lines in sections:
        clauses: list[tuple[str, list[str]]] = []
        intro_lines: list[str] = []
        active_clause_num: str | None = None
        active_clause_lines: list[str] = []

        for ln in lines:
            m_cl = _CLAUSE_RE.match(ln)
            if m_cl:
                if active_clause_num is not None:
                    clauses.append((active_clause_num, active_clause_lines))
                active_clause_num = m_cl.group(1)
                rest = m_cl.group(2).strip()
                # Remove "**" remanescentes no início do título da cláusula
                rest_clean = rest.lstrip("*").strip()
                rest_clean = rest_clean.replace("**", "")
                rest_clean = _BRACKET_REF_RE.sub("", rest_clean).strip(": -")
                active_clause_lines = [rest_clean] if rest_clean else []
            else:
                if active_clause_num is not None:
                    active_clause_lines.append(ln.replace("**", ""))
                else:
                    intro_lines.append(ln.replace("**", ""))

        if active_clause_num is not None:
            clauses.append((active_clause_num, active_clause_lines))

        if clauses:
            intro_prefix = (" ".join(intro_lines) + " ") if intro_lines else ""
            for cl_num, cl_lines in clauses:
                section_ref = f"§{cl_num}"
                clause_body = " ".join(cl_lines).strip()
                excerpt = clause_body if clause_body else intro_prefix.strip()
                contextual = (
                    f"[{doc_id} | {doc_title} | {event_key} | Seção {sec_num}: {sec_title} {section_ref} | "
                    f"Sensores: {tags_str}] {intro_prefix}{clause_body}"
                )
                chunks.append(
                    SOPChunk(
                        chunk_id=f"{doc_id}:{section_ref}",
                        doc_id=doc_id,
                        section=section_ref,
                        section_title=sec_title,
                        event_class=event_class,
                        event_key=event_key,
                        domain=domain,
                        primary_tags=primary_tags,
                        excerpt=excerpt,
                        contextual_text=contextual,
                        source_file=path.name,
                    )
                )
        else:
            section_ref = f"§{sec_num}"
            excerpt = " ".join(intro_lines).strip()
            contextual = (
                f"[{doc_id} | {doc_title} | {event_key} | Seção {sec_num}: {sec_title} {section_ref} | "
                f"Sensores: {tags_str}] {excerpt}"
            )
            chunks.append(
                SOPChunk(
                    chunk_id=f"{doc_id}:{section_ref}",
                    doc_id=doc_id,
                    section=section_ref,
                    section_title=sec_title,
                    event_class=event_class,
                    event_key=event_key,
                    domain=domain,
                    primary_tags=primary_tags,
                    excerpt=excerpt,
                    contextual_text=contextual,
                    source_file=path.name,
                )
            )

    return chunks


class HybridSOPIndex:
    """Índice híbrido `BM25 + Dense Vector` com fusão RRF e verificação exata de seções."""

    def __init__(
        self,
        sops_dir: Path = DEFAULT_SOPS_DIR,
        dense_embed_fn: Callable[[list[str]], np.ndarray] | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.sops_dir = Path(sops_dir)
        self.rrf_k = rrf_k
        self._external_embed_fn = dense_embed_fn

        sop_files = sorted(
            p for p in self.sops_dir.glob("*.md") if not p.name.startswith("_") and p.name.upper().startswith("SOP-")
        )
        if not sop_files:
            raise FileNotFoundError(f"Nenhum arquivo SOP-*.md encontrado em {self.sops_dir}")

        self.chunks: list[SOPChunk] = []
        for fp in sop_files:
            self.chunks.extend(parse_sop_markdown(fp))

        self._section_catalog: dict[tuple[str, str], SOPChunk] = {
            (c.doc_id, c.section): c for c in self.chunks
        }

        corpus_texts = [c.contextual_text for c in self.chunks]
        tokenized = [_tokenize(t) for t in corpus_texts]
        self._bm25 = BM25Okapi(tokenized)

        self._tfidf: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None
        self._dense_matrix = self._fit_dense_embeddings(corpus_texts)

    def _fit_dense_embeddings(self, texts: list[str]) -> np.ndarray:
        if self._external_embed_fn is not None:
            mat = np.asarray(self._external_embed_fn(texts), dtype=np.float64)
            return normalize(mat, norm="l2")

        self._tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True)
        tfidf_mat = self._tfidf.fit_transform(texts)
        max_comp = min(48, tfidf_mat.shape[0] - 1, tfidf_mat.shape[1] - 1)
        if max_comp >= 2:
            self._svd = TruncatedSVD(n_components=max_comp, random_state=42)
            dense = self._svd.fit_transform(tfidf_mat)
            return normalize(dense, norm="l2")
        return normalize(tfidf_mat.toarray(), norm="l2")

    def _encode_query_dense(self, query: str) -> np.ndarray:
        if self._external_embed_fn is not None:
            vec = np.asarray(self._external_embed_fn([query]), dtype=np.float64)
            return normalize(vec, norm="l2")[0]

        assert self._tfidf is not None
        q_tfidf = self._tfidf.transform([query])
        if self._svd is not None:
            q_dense = self._svd.transform(q_tfidf)
            return normalize(q_dense, norm="l2")[0]
        return normalize(q_tfidf.toarray(), norm="l2")[0]

    def has_section(self, doc_id: str, section: str) -> bool:
        norm_sec = section if section.startswith("§") else f"§{section}"
        return (doc_id.strip(), norm_sec.strip()) in self._section_catalog

    def get_chunk(self, doc_id: str, section: str) -> SOPChunk | None:
        norm_sec = section if section.startswith("§") else f"§{section}"
        return self._section_catalog.get((doc_id.strip(), norm_sec.strip()))

    def search(
        self,
        query: str,
        event_class: int | None = None,
        top_k: int = 5,
        include_general_sops: bool = True,
    ) -> list[RetrievedChunk]:
        """Recupera chunks combinando `BM25` + `Dense Cosine` via Reciprocal Rank Fusion (`RRF`)."""
        candidate_indices = [
            idx
            for idx, ch in enumerate(self.chunks)
            if event_class is None
            or event_class < 0
            or ch.event_class == event_class
            or (include_general_sops and ch.event_class is None)
        ]
        if not candidate_indices:
            candidate_indices = list(range(len(self.chunks)))

        q_tokens = _tokenize(query)
        bm25_all = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float64)
        q_vec = self._encode_query_dense(query)
        dense_all = self._dense_matrix @ q_vec

        cand_bm25 = [(idx, float(bm25_all[idx])) for idx in candidate_indices]
        cand_dense = [(idx, float(dense_all[idx])) for idx in candidate_indices]

        cand_bm25.sort(key=lambda x: x[1], reverse=True)
        cand_dense.sort(key=lambda x: x[1], reverse=True)

        bm25_ranks = {idx: rank + 1 for rank, (idx, _) in enumerate(cand_bm25)}
        dense_ranks = {idx: rank + 1 for rank, (idx, _) in enumerate(cand_dense)}

        fused: list[RetrievedChunk] = []
        for idx in candidate_indices:
            r_b = bm25_ranks[idx]
            r_d = dense_ranks[idx]
            score = (1.0 / (self.rrf_k + r_b)) + (1.0 / (self.rrf_k + r_d))
            # Leve bônus de especificidade quando o chunk pertence exatamente à classe detectada
            if event_class is not None and event_class >= 0 and self.chunks[idx].event_class == event_class:
                score += 0.002
            fused.append(
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    rrf_score=round(score, 6),
                    bm25_rank=r_b,
                    dense_rank=r_d,
                )
            )

        fused.sort(key=lambda item: item.rrf_score, reverse=True)
        return fused[: max(1, top_k)]
