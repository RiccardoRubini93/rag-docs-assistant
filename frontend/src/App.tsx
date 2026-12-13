import { useState } from "react";
import { Sidebar } from "./components/Sidebar";
import { Chat } from "./components/Chat";
import { DocumentsPanel } from "./components/DocumentsPanel";
import { SourcePane } from "./components/Citations";
import { OcrPane } from "./components/OcrPane";
import { USE_MOCKS } from "./api/client";
import type { Citation, DocumentInfo } from "./api/types";

export default function App() {
  const [conv, setConv] = useState<string | null>(null);
  const [source, setSource] = useState<Citation | null>(null);
  const [ocrDoc, setOcrDoc] = useState<DocumentInfo | null>(null);
  return (
    <div className="app">
      <header><h1>Docs Assistant</h1>{USE_MOCKS && <span className="badge badge-processing">mock mode</span>}</header>
      <div className="layout">
        <div className="left">
          <Sidebar activeId={conv} onSelect={(id) => { setConv(id); setSource(null); }} onNew={() => { setConv(null); setSource(null); }} />
          <DocumentsPanel onOpenOcr={(d) => { setOcrDoc(d); setSource(null); }} />
        </div>
        <main><Chat conversationId={conv} onConversation={setConv} onOpenCitation={(c) => { setSource(c); setOcrDoc(null); }} /></main>
        {source && <SourcePane citation={source} onClose={() => setSource(null)} />}
        {ocrDoc && !source && <OcrPane doc={ocrDoc} onClose={() => setOcrDoc(null)} />}
      </div>
    </div>
  );
}
