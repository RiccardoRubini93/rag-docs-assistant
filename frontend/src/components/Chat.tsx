import { FormEvent, useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import { CitationList } from "./Citations";
import type { Citation, DocumentInfo, Message } from "../api/types";
import { isUsable } from "../lib";

export function MessageView({ m, onOpen }: { m: Message; onOpen: (c: Citation) => void }) {
  if (m.role === "user") return <li className="msg user"><div className="bubble">{m.content}</div></li>;
  const fallback = m.status === "fallback";
  return (
    <li className={`msg assistant${fallback ? " fallback" : ""}`}>
      <div className="bubble">
        {fallback && <p className="fallback-title" role="status">🔍 Not found in documents</p>}
        <p>{m.content}</p>
        <CitationList citations={m.citations} onOpen={onOpen} />
      </div>
    </li>
  );
}

export function Chat({ conversationId, onConversation, onOpenCitation }: {
  conversationId: string | null; onConversation: (id: string) => void; onOpenCitation: (c: Citation) => void;
}) {
  const qc = useQueryClient();
  const [text, setText] = useState("");
  const [local, setLocal] = useState<Message[]>([]);
  const [selected, setSelected] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const end = useRef<HTMLDivElement>(null);

  const convQ = useQuery({
    queryKey: ["conversation", conversationId], queryFn: () => api.getConversation(conversationId!),
    enabled: !!conversationId,
  });
  const docsQ = useQuery({ queryKey: ["documents"], queryFn: api.listDocuments });
  const usable = (docsQ.data?.items ?? []).filter((d: DocumentInfo) => isUsable(d.status));

  const ownId = useRef<string | null>(null);
  useEffect(() => {
    if (conversationId && conversationId === ownId.current) return; // id came from our own send; keep local messages
    setLocal([]); setError(null);
  }, [conversationId]);

  const send = useMutation({
    mutationFn: (q: string) => api.chat({ question: q, conversation_id: conversationId, document_ids: selected.length ? selected : null }),
    onSuccess: (r, q) => {
      const now = new Date().toISOString();
      setLocal((l) => [...l,
        { id: "u" + Date.now(), role: "user", content: q, citations: [], created_at: now },
        { id: "a" + Date.now(), role: "assistant", content: r.answer, status: r.status, citations: r.citations, created_at: now }]);
      qc.invalidateQueries({ queryKey: ["conversations"] });
      if (r.conversation_id !== conversationId) ownId.current = r.conversation_id;
      if (r.conversation_id !== conversationId) onConversation(r.conversation_id);
    },
    onError: (e: Error) => setError(e.message),
  });

  // Once the server copy is loaded it includes local messages; avoid duplicates.
  const server = convQ.data?.messages ?? [];
  const messages = conversationId && convQ.data && server.length >= local.length ? server : [...server, ...local];
  useEffect(() => { end.current?.scrollIntoView?.({ block: "end" }); }, [messages.length, send.isPending]);

  const submit = (e: FormEvent) => {
    e.preventDefault();
    const q = text.trim();
    if (!q || send.isPending) return;
    setText(""); setError(null);
    send.mutate(q);
  };
  const pendingQ = send.isPending ? send.variables : null;

  return (
    <section className="chat" aria-label="Chat">
      <details className="filter">
        <summary>Search in: {selected.length ? `${selected.length} selected` : "all documents"}</summary>
        <fieldset>
          <legend className="sr-only">Restrict search to documents</legend>
          {usable.length === 0 && <span className="muted">No ready documents.</span>}
          {usable.map((d) => (
            <label key={d.id}>
              <input type="checkbox" checked={selected.includes(d.id)}
                onChange={(e) => setSelected((s) => (e.target.checked ? [...s, d.id] : s.filter((x) => x !== d.id)))} /> {d.name}
            </label>
          ))}
        </fieldset>
      </details>
      <ul className="messages" aria-live="polite">
        {messages.length === 0 && !pendingQ && <li className="muted empty">Ask a question about your documents.</li>}
        {messages.map((m) => <MessageView key={m.id} m={m} onOpen={onOpenCitation} />)}
        {pendingQ && <li className="msg user"><div className="bubble">{pendingQ}</div></li>}
        {send.isPending && <li className="msg assistant"><div className="bubble typing" role="status" aria-label="Assistant is thinking">Thinking<span>.</span><span>.</span><span>.</span></div></li>}
        <div ref={end} />
      </ul>
      {error && <p className="doc-error" role="alert">Error: {error}</p>}
      <form className="composer" onSubmit={submit}>
        <label htmlFor="q" className="sr-only">Your question</label>
        <textarea id="q" value={text} rows={2} maxLength={4000} placeholder="Ask a question…"
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(e as unknown as FormEvent); } }} />
        <button type="submit" disabled={!text.trim() || send.isPending}>Send</button>
      </form>
    </section>
  );
}
