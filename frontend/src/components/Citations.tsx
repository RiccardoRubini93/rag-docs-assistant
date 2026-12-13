import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api, fileUrl } from "../api/client";
import { citationLocation, isPdf } from "../lib";
import type { Citation } from "../api/types";

export function CitationChip({ citation, index, onOpen }: { citation: Citation; index: number; onOpen: (c: Citation) => void }) {
  const loc = citationLocation(citation);
  return (
    <button className="chip" onClick={() => onOpen(citation)} title={citation.excerpt}
      aria-label={`Source ${index}: ${citation.document_name}${loc ? ", " + loc : ""}. Open source`}>
      <span className="chip-n">{index}</span>
      <span className="chip-doc">{citation.document_name}</span>
      {loc && <span className="chip-loc">{loc}</span>}
    </button>
  );
}

export function CitationList({ citations, onOpen }: { citations: Citation[]; onOpen: (c: Citation) => void }) {
  if (!citations.length) return null;
  return (
    <div className="citations" aria-label="Sources">
      {citations.map((c, i) => (
        <div key={c.chunk_id + i} className="citation">
          <CitationChip citation={c} index={i + 1} onOpen={onOpen} />
          <details>
            <summary>Excerpt {i + 1}</summary>
            <blockquote>{c.excerpt}</blockquote>
          </details>
        </div>
      ))}
    </div>
  );
}

/** Side pane showing the opened source. PDFs: embedded viewer at the cited page. Others: excerpt + page text. */
export function SourcePane({ citation, onClose }: { citation: Citation; onClose: () => void }) {
  const pdf = isPdf(citation.document_name);
  const [full, setFull] = useState(false);
  const page = citation.page_number;
  const pageQ = useQuery({
    queryKey: ["page", citation.document_id, page],
    queryFn: () => api.getPage(citation.document_id, page!),
    enabled: !pdf && page != null,
  });
  return (
    <aside className="source-pane" aria-label="Source viewer">
      <div className="source-head">
        <strong>{citation.document_name}</strong> <span className="muted">{citationLocation(citation)}</span>
        <button onClick={onClose} aria-label="Close source viewer">✕</button>
      </div>
      {pdf ? (
        <>
          <iframe title={`${citation.document_name} viewer`} src={fileUrl(citation.document_id, page)} className="pdf-frame" />
          <a href={fileUrl(citation.document_id, page)} target="_blank" rel="noreferrer">Open in new tab</a>
        </>
      ) : (
        <>
          <h3>Cited excerpt</h3>
          <blockquote className="excerpt">{citation.excerpt}</blockquote>
          {page != null && (
            <>
              <button onClick={() => setFull((v) => !v)} aria-expanded={full}>{full ? "Hide" : "Show"} full page text</button>
              {full && (pageQ.isLoading ? <p>Loading…</p> : pageQ.isError ? <p className="doc-error" role="alert">Could not load page text.</p> : <pre className="page-text">{pageQ.data?.text}</pre>)}
            </>
          )}
        </>
      )}
    </aside>
  );
}
