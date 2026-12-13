import type { ChatRequest, ChatResponse, Conversation, ConversationList, DocumentInfo, DocumentList, OcrResult, PageInfo, Message } from "./types";

const uid = () => crypto.randomUUID();
const delay = (ms = 250) => new Promise((r) => setTimeout(r, ms));
const now = () => new Date().toISOString();

const docs: DocumentInfo[] = [
  { id: "11111111-1111-4111-8111-111111111111", name: "handbook.pdf", mime_type: "application/pdf", size_bytes: 480000, page_count: 12, status: "ready", warnings: [], created_at: now() },
  { id: "22222222-2222-4222-8222-222222222222", name: "budget.xlsx", mime_type: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", size_bytes: 22000, page_count: 3, status: "ready_with_warnings", warnings: ["Sheet 'Notes' has merged cells; some values may be missing"], created_at: now() },
  { id: "33333333-3333-4333-8333-333333333333", name: "broken.docx", mime_type: "application/vnd.openxmlformats-officedocument.wordprocessingml.document", size_bytes: 900, status: "failed", warnings: [], error: "Could not parse file: corrupt archive", created_at: now() },
];
const convs: Conversation[] = [];

export const mockApi = {
  async getOcr(id: string): Promise<OcrResult> {
    await delay(100);
    const d = docs.find((x) => x.id === id);
    return { document_id: id, document_name: d?.name ?? "document", pages: [
      { page_number: 1, is_scanned: true, ocr_confidence: 95.5, text: "Price List\n| Cold storage | per pallet day | 2./5 |", suspicious: ["2./5"] },
      { page_number: 2, is_scanned: false, ocr_confidence: null, text: "Text layer page.", suspicious: [] },
    ] };
  },
  async listDocuments(): Promise<DocumentList> {
    await delay(100);
    // advance simulated processing
    for (const d of docs) {
      if (d.status === "queued") d.status = "processing";
      else if (d.status === "processing") { d.status = "ready"; d.page_count = 4; }
    }
    return { items: docs.map((d) => ({ ...d })), total: docs.length };
  },
  async uploadDocument(file: File): Promise<DocumentInfo> {
    await delay();
    const d: DocumentInfo = { id: uid(), name: file.name, mime_type: file.type, size_bytes: file.size, status: "queued", warnings: [], created_at: now() };
    docs.unshift(d);
    return { ...d };
  },
  async deleteDocument(id: string): Promise<void> {
    await delay(100);
    const i = docs.findIndex((d) => d.id === id);
    if (i >= 0) docs.splice(i, 1);
  },
  async reprocessDocument(id: string): Promise<DocumentInfo> {
    await delay(100);
    const d = docs.find((x) => x.id === id)!;
    d.status = "queued"; d.error = null;
    return { ...d };
  },
  async getPage(id: string, n: number): Promise<PageInfo> {
    await delay(100);
    return { document_id: id, page_number: n, page_label: String(n), text: `(mock) Full text of page ${n}.\n\nEmployees are entitled to 25 days of paid vacation per year. Unused days may be carried over until March 31.` };
  },
  async chat(req: ChatRequest): Promise<ChatResponse> {
    await delay(700);
    let conv = convs.find((c) => c.id === req.conversation_id);
    if (!conv) { conv = { id: uid(), title: req.question.slice(0, 60), created_at: now(), messages: [] }; convs.unshift(conv); }
    const fallback = /unknown|xyz|weather/i.test(req.question);
    const citations = fallback ? [] : [
      { document_id: docs[0].id, document_name: docs[0].name, page_number: 3, page_label: "3", excerpt: "Employees are entitled to 25 days of paid vacation per year.", chunk_id: "c1" },
      { document_id: docs[1].id, document_name: docs[1].name, sheet_name: "Q1", cell_range: "B2:D9", excerpt: "Vacation accrual budget: 25 days x headcount.", chunk_id: "c2" },
      { document_id: "44444444-4444-4444-8444-444444444444", document_name: "policy.docx", section: "2.1 Leave", excerpt: "Leave must be approved by the line manager.", chunk_id: "c3" },
    ];
    const user: Message = { id: uid(), role: "user", content: req.question, citations: [], created_at: now() };
    const answer: Message = {
      id: uid(), role: "assistant", created_at: now(), citations,
      status: fallback ? "fallback" : "answered",
      content: fallback ? "I couldn't find this in the uploaded documents." : "You get 25 days of paid vacation per year [1][2]. Leave needs manager approval [3].",
    };
    conv.messages.push(user, answer);
    return { conversation_id: conv.id, answer: answer.content, status: answer.status!, citations, trace: {} };
  },
  async listConversations(): Promise<ConversationList> {
    await delay(100);
    return { items: convs.map((c) => ({ ...c, messages: [] })), total: convs.length };
  },
  async getConversation(id: string): Promise<Conversation> {
    await delay(100);
    return structuredClone(convs.find((c) => c.id === id)!);
  },
};
