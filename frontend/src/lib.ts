import type { Citation, DocumentStatus } from "./api/types";

export const STATUS_LABEL: Record<DocumentStatus, string> = {
  queued: "Queued", processing: "Processing", ready: "Ready", ready_with_warnings: "Ready (warnings)", failed: "Failed",
};
export const isPending = (s: DocumentStatus) => s === "queued" || s === "processing";
export const isUsable = (s: DocumentStatus) => s === "ready" || s === "ready_with_warnings";

/** Human-readable location of a citation: page, sheet + range, or section. */
export function citationLocation(c: Citation): string {
  if (c.sheet_name) return c.cell_range ? `${c.sheet_name}!${c.cell_range}` : c.sheet_name;
  if (c.page_number != null) return `p. ${c.page_label || c.page_number}`;
  if (c.section) return c.section;
  return "";
}
export const isPdf = (name: string) => /\.pdf$/i.test(name);
