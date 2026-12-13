import { mockApi } from "./mock";
import type { ChatRequest, ChatResponse, Conversation, ConversationList, DocumentInfo, DocumentList, OcrResult, PageInfo } from "./types";

export const USE_MOCKS = import.meta.env.VITE_USE_MOCKS === "true";
const BASE = "/api/v1";

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(BASE + path, init);
  if (!res.ok) {
    let detail = res.statusText;
    try { const b = await res.json(); if (b?.detail) detail = typeof b.detail === "string" ? b.detail : JSON.stringify(b.detail); } catch { /* ignore */ }
    throw new ApiError(res.status, res.status === 501 ? "Not implemented on the server yet" : detail);
  }
  return res.status === 204 ? (undefined as T) : ((await res.json()) as T);
}
const json = (method: string, body?: unknown): RequestInit => ({
  method, headers: { "Content-Type": "application/json" }, body: body === undefined ? undefined : JSON.stringify(body),
});

const real = {
  listDocuments: () => request<DocumentList>("/documents"),
  uploadDocument: (file: File) => { const fd = new FormData(); fd.append("file", file); return request<DocumentInfo>("/documents", { method: "POST", body: fd }); },
  deleteDocument: (id: string) => request<void>(`/documents/${id}`, { method: "DELETE" }),
  reprocessDocument: (id: string) => request<DocumentInfo>(`/documents/${id}/reprocess`, json("POST")),
  getPage: (id: string, n: number) => request<PageInfo>(`/documents/${id}/pages/${n}`),
  getOcr: (id: string) => request<OcrResult>(`/documents/${id}/ocr`),
  chat: (req: ChatRequest) => request<ChatResponse>("/chat", json("POST", req)),
  listConversations: () => request<ConversationList>("/conversations"),
  getConversation: (id: string) => request<Conversation>(`/conversations/${id}`),
};

export const api: typeof real = USE_MOCKS ? mockApi : real;
export const fileUrl = (id: string, page?: number | null) => `${BASE}/documents/${id}/file${page ? `#page=${page}` : ""}`;
