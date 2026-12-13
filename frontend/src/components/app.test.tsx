import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { MessageView } from "./Chat";
import { CitationChip } from "./Citations";
import { DocumentRow } from "./DocumentsPanel";
import { citationLocation } from "../lib";
import type { Citation, DocumentInfo, Message } from "../api/types";

const base = { document_id: "d1", document_name: "a.pdf", excerpt: "ex", chunk_id: "c" };
const doc = (o: Partial<DocumentInfo>): DocumentInfo => ({ id: "1", name: "f.pdf", status: "ready", warnings: [], created_at: "", ...o });

describe("citation location", () => {
  it("formats page, sheet+range, section", () => {
    expect(citationLocation({ ...base, page_number: 3 })).toBe("p. 3");
    expect(citationLocation({ ...base, sheet_name: "Q1", cell_range: "B2:D9" })).toBe("Q1!B2:D9");
    expect(citationLocation({ ...base, section: "2.1 Leave" })).toBe("2.1 Leave");
  });
});

describe("CitationChip", () => {
  it("shows number, doc, location, and opens on click", async () => {
    const c: Citation = { ...base, page_number: 5 };
    const open = vi.fn();
    render(<CitationChip citation={c} index={2} onOpen={open} />);
    const b = screen.getByRole("button", { name: /Source 2: a\.pdf, p\. 5/ });
    expect(b).toHaveTextContent("2");
    expect(b).toHaveAttribute("title", "ex");
    await userEvent.click(b);
    expect(open).toHaveBeenCalledWith(c);
  });
});

describe("fallback state", () => {
  const m = (status: Message["status"]): Message => ({ id: "1", role: "assistant", content: "hello", status, citations: [], created_at: "" });
  it("renders fallback styling", () => {
    const { container } = render(<ul><MessageView m={m("fallback")} onOpen={() => {}} /></ul>);
    expect(screen.getByText(/Not found in documents/)).toBeInTheDocument();
    expect(container.querySelector(".msg.fallback")).not.toBeNull();
  });
  it("does not for answered", () => {
    render(<ul><MessageView m={m("answered")} onOpen={() => {}} /></ul>);
    expect(screen.queryByText(/Not found in documents/)).toBeNull();
  });
});

describe("document status", () => {
  it.each([["queued","Queued"],["processing","Processing"],["ready","Ready"],["ready_with_warnings","Ready (warnings)"],["failed","Failed"]] as const)("%s badge", (s, label) => {
    render(<ul><DocumentRow doc={doc({ status: s })} /></ul>);
    expect(screen.getByTestId("status-badge")).toHaveTextContent(label);
  });
  it("shows error and warnings; reprocess disabled while processing", () => {
    render(<ul><DocumentRow doc={doc({ status: "failed", error: "boom", warnings: ["w1"] })} onReprocess={() => {}} /></ul>);
    expect(screen.getByRole("alert")).toHaveTextContent("boom");
    expect(screen.getByText(/w1/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Reprocess/ })).toBeEnabled();
  });
  it("disables reprocess when processing", () => {
    render(<ul><DocumentRow doc={doc({ status: "processing" })} onReprocess={() => {}} /></ul>);
    expect(screen.getByRole("button", { name: /Reprocess/ })).toBeDisabled();
  });
});
