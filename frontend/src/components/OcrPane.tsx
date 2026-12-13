import { Fragment } from "react";
import { useQuery } from "@tanstack/react-query";
import { api, fileUrl } from "../api/client";
import type { DocumentInfo } from "../api/types";

// Wraps every suspicious token of `text` in <mark> so a reader can compare it with the original page.
function Highlighted({ text, tokens }: { text: string; tokens: string[] }) {
  if (tokens.length === 0) return <>{text}</>;
  const esc = tokens.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const parts = text.split(new RegExp(`(${esc.join("|")})`, "g"));
  return <>{parts.map((p, i) => (tokens.includes(p) ? <mark key={i} title="Possible OCR mistake">{p}</mark> : <Fragment key={i}>{p}</Fragment>))}</>;
}

export function OcrPane({ doc, onClose }: { doc: DocumentInfo; onClose: () => void }) {
  const q = useQuery({ queryKey: ["ocr", doc.id, doc.updated_at], queryFn: () => api.getOcr(doc.id) });
  const scanned = q.data?.pages.filter((p) => p.is_scanned).length ?? 0;
  return (
    <aside className="source-pane ocr-pane" aria-label={`OCR result of ${doc.name}`}>
      <div className="source-head">
        <strong title={doc.name}>OCR · {doc.name}</strong>
        <button onClick={onClose} aria-label="Close OCR panel">Close</button>
      </div>
      {q.isLoading && <p>Loading…</p>}
      {q.isError && <p className="doc-error" role="alert">Could not load the OCR result: {(q.error as Error).message}</p>}
      {q.data && (
        <>
          <p className="muted">{scanned === 0 ? "No page needed OCR: the text comes from the file's text layer." : `${scanned} of ${q.data.pages.length} pages were read with OCR.`}</p>
          {q.data.pages.map((p) => (
            <section key={p.page_number} className="ocr-page">
              <div className="ocr-page-head">
                <strong>Page {p.page_label ?? p.page_number}</strong>
                {p.is_scanned
                  ? <span className={`badge ${p.ocr_confidence != null && p.ocr_confidence < 80 ? "badge-ready_with_warnings" : "badge-ready"}`}>Scanned · OCR {p.ocr_confidence != null ? `${p.ocr_confidence.toFixed(1)}%` : "n/a"}</span>
                  : <span className="badge">Text layer</span>}
                <a href={fileUrl(doc.id, p.page_number)} target="_blank" rel="noreferrer">Open original</a>
              </div>
              {p.suspicious.length > 0 && <p className="doc-warnings">⚠ Check by eye: {p.suspicious.join(", ")}</p>}
              <pre className="page-text"><Highlighted text={p.text} tokens={p.suspicious} /></pre>
            </section>
          ))}
        </>
      )}
    </aside>
  );
}
