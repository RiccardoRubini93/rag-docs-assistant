import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";

export function Sidebar({ activeId, onSelect, onNew }: { activeId: string | null; onSelect: (id: string) => void; onNew: () => void }) {
  const q = useQuery({ queryKey: ["conversations"], queryFn: api.listConversations });
  return (
    <nav className="sidebar" aria-label="Conversations">
      <button className="primary" onClick={onNew}>+ New conversation</button>
      {q.isError && <p className="doc-error" role="alert">Could not load history.</p>}
      <ul>
        {q.data?.items.map((c) => (
          <li key={c.id}>
            <button className={c.id === activeId ? "active" : ""} aria-current={c.id === activeId ? "true" : undefined} onClick={() => onSelect(c.id)}>
              {c.title || "Untitled"}
            </button>
          </li>
        ))}
      </ul>
      {q.data?.items.length === 0 && <p className="muted">No conversations yet.</p>}
    </nav>
  );
}
