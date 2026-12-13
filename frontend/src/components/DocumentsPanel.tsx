import { useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import { STATUS_LABEL, isPending } from "../lib";
import type { DocumentInfo } from "../api/types";

export function StatusBadge({ status }: { status: DocumentInfo["status"] }) {
  return <span className={`badge badge-${status}`} data-testid="status-badge">{STATUS_LABEL[status]}</span>;
}

export function DocumentRow({ doc, onDelete, onReprocess, onOcr }: { doc: DocumentInfo; onDelete?: (d: DocumentInfo) => void; onReprocess?: (d: DocumentInfo) => void; onOcr?: (d: DocumentInfo) => void }) {
  return (
    <li className="doc">
      <div className="doc-head">
        <span className="doc-name" title={doc.name}>{doc.name}</span>
        <StatusBadge status={doc.status} />
      </div>
      {doc.error && <p className="doc-error" role="alert">{doc.error}</p>}
      {doc.warnings.length > 0 && (
        <ul className="doc-warnings" aria-label={`Warnings for ${doc.name}`}>
          {doc.warnings.map((w, i) => <li key={i}>⚠ {w}</li>)}
        </ul>
      )}
      <div className="doc-actions">
        {onOcr && (doc.status === "ready" || doc.status === "ready_with_warnings") && <button onClick={() => onOcr(doc)} aria-label={`OCR result of ${doc.name}`}>OCR</button>}
        {onReprocess && <button onClick={() => onReprocess(doc)} disabled={isPending(doc.status)} aria-label={`Reprocess ${doc.name}`}>Reprocess</button>}
        {onDelete && <button className="danger" onClick={() => onDelete(doc)} aria-label={`Delete ${doc.name}`}>Delete</button>}
      </div>
    </li>
  );
}

const ACCEPT = ".pdf,.docx,.xlsx";

export function DocumentsPanel({ onOpenOcr }: { onOpenOcr?: (d: DocumentInfo) => void }) {
  const qc = useQueryClient();
  const input = useRef<HTMLInputElement>(null);
  const [drag, setDrag] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const q = useQuery({
    queryKey: ["documents"], queryFn: api.listDocuments,
    refetchInterval: (query) => (query.state.data?.items.some((d) => isPending(d.status)) ? 2000 : false),
  });
  const refresh = () => qc.invalidateQueries({ queryKey: ["documents"] });
  const upload = useMutation({ mutationFn: api.uploadDocument, onSuccess: refresh, onError: (e: Error) => setMsg(`Upload failed: ${e.message}`) });
  const del = useMutation({ mutationFn: api.deleteDocument, onSuccess: refresh, onError: (e: Error) => setMsg(`Delete failed: ${e.message}`) });
  const re = useMutation({ mutationFn: api.reprocessDocument, onSuccess: refresh, onError: (e: Error) => setMsg(`Reprocess failed: ${e.message}`) });

  const handleFiles = (files: FileList | null) => {
    setMsg(null);
    Array.from(files ?? []).forEach((f) => {
      if (!/\.(pdf|docx|xlsx)$/i.test(f.name)) setMsg(`${f.name}: unsupported type (use PDF, DOCX or XLSX)`);
      else upload.mutate(f);
    });
  };

  return (
    <section className="panel" aria-labelledby="docs-h">
      <h2 id="docs-h">Documents</h2>
      <div
        className={`dropzone${drag ? " drag" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); handleFiles(e.dataTransfer.files); }}
      >
        <p>Drop PDF, DOCX or XLSX here</p>
        <button onClick={() => input.current?.click()} disabled={upload.isPending}>{upload.isPending ? "Uploading…" : "Choose files"}</button>
        <input ref={input} type="file" multiple accept={ACCEPT} hidden aria-label="Upload documents" onChange={(e) => { handleFiles(e.target.files); e.target.value = ""; }} />
      </div>
      {msg && <p className="doc-error" role="alert">{msg}</p>}
      {q.isLoading && <p>Loading…</p>}
      {q.isError && <p className="doc-error" role="alert">Could not load documents: {(q.error as Error).message}</p>}
      {q.data && q.data.items.length === 0 && <p className="muted">No documents yet.</p>}
      <ul className="doc-list">
        {q.data?.items.map((d) => (
          <DocumentRow key={d.id} doc={d} onOcr={onOpenOcr} onReprocess={(x) => re.mutate(x.id)}
            onDelete={(x) => { if (window.confirm(`Delete "${x.name}"? This cannot be undone.`)) del.mutate(x.id); }} />
        ))}
      </ul>
    </section>
  );
}
