// Types mirror backend/app/api/schemas.py. Keep in sync.
export type DocumentStatus = "queued" | "processing" | "ready" | "ready_with_warnings" | "failed";

export interface DocumentInfo {
  id: string;
  name: string;
  mime_type?: string | null;
  size_bytes?: number | null;
  page_count?: number | null;
  status: DocumentStatus;
  warnings: string[];
  error?: string | null;
  created_at: string;
  updated_at?: string | null;
}
export interface DocumentList { items: DocumentInfo[]; total: number }
export interface PageInfo {
  document_id: string; page_number: number; page_label?: string | null; text: string; image_url?: string | null;
}
export interface OcrPage {
  page_number: number; page_label?: string | null; is_scanned: boolean; ocr_confidence?: number | null;
  text: string; suspicious: string[];
}
export interface OcrResult { document_id: string; document_name: string; pages: OcrPage[] }
export interface Citation {
  document_id: string; document_name: string;
  page_number?: number | null; page_label?: string | null;
  sheet_name?: string | null; cell_range?: string | null; section?: string | null;
  excerpt: string; chunk_id: string;
}
export type AnswerStatus = "answered" | "fallback";
export interface ChatRequest { question: string; conversation_id?: string | null; document_ids?: string[] | null }
export interface ChatResponse {
  conversation_id: string; answer: string; status: AnswerStatus; citations: Citation[]; trace: Record<string, unknown>;
}
export interface Message {
  id: string; role: "user" | "assistant"; content: string; status?: AnswerStatus | null;
  citations: Citation[]; created_at: string;
}
export interface Conversation { id: string; title?: string | null; created_at: string; messages: Message[] }
export interface ConversationList { items: Conversation[]; total: number }
