"""Ingestion worker: `python -m app.ingestion.worker`.

Polls ingestion_jobs with SELECT ... FOR UPDATE SKIP LOCKED. Job: queued -> processing -> ready | failed.
Document: queued -> processing -> ready | ready_with_warnings | failed.
Restart safety: a job stuck in 'processing' longer than STALE_AFTER_SECONDS (worker died) is re-queued.
"""
import logging
import time
import traceback

from sqlalchemy import func, select, text, update
from sqlalchemy.orm import Session

from app.db.models import Document, IngestionJob
from app.db.session import session_scope

from .pipeline import process_document

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("worker")

STALE_AFTER_SECONDS = 600
POLL_INTERVAL = 2.0


def requeue_stale(session: Session, older_than_seconds: int = STALE_AFTER_SECONDS) -> int:
    res = session.execute(
        update(IngestionJob)
        .where(IngestionJob.status == "processing",
               IngestionJob.updated_at < func.now() - text(f"interval '{int(older_than_seconds)} seconds'"))
        .values(status="queued"))
    return res.rowcount or 0


def claim_job(session: Session):
    """Atomically claim the oldest queued job; returns (job_id, document_id) or None. Caller commits."""
    job = session.scalars(
        select(IngestionJob).where(IngestionJob.status == "queued")
        .order_by(IngestionJob.created_at).limit(1).with_for_update(skip_locked=True)).first()
    if job is None:
        return None
    job.status, job.attempts, job.error = "processing", job.attempts + 1, None
    job.started_at = func.now()
    doc = session.get(Document, job.document_id)
    if doc is not None:
        doc.status, doc.error = "processing", None
    return job.id, job.document_id


def run_job(job_id, document_id, embedder=None) -> str:
    """Process a claimed job in its own transaction; record the outcome. Returns the final job status."""
    try:
        with session_scope() as s:
            doc = s.get(Document, document_id)
            if doc is None:
                raise RuntimeError("document no longer exists")
            final = process_document(s, doc, embedder)
            doc.status = final
            job = s.get(IngestionJob, job_id)
            job.status, job.error, job.finished_at = "ready", None, func.now()
        return "ready"
    except Exception as e:
        log.error("job %s failed: %s", job_id, traceback.format_exc())
        msg = f"{type(e).__name__}: {e}"[:2000]
        with session_scope() as s:  # failed work was rolled back above; record the failure
            job = s.get(IngestionJob, job_id)
            job.status, job.error, job.finished_at = "failed", msg, func.now()
            doc = s.get(Document, document_id)
            if doc is not None:
                doc.status, doc.error = "failed", msg
        return "failed"


def run_once(embedder=None) -> bool:
    """Handle at most one job. Returns True if a job was processed."""
    with session_scope() as s:
        requeue_stale(s)
        claimed = claim_job(s)
    if claimed is None:
        return False
    log.info("processing job %s (document %s)", *claimed)
    log.info("job %s -> %s", claimed[0], run_job(*claimed, embedder=embedder))
    return True


def main() -> None:
    log.info("worker started")
    while True:
        try:
            if run_once():
                continue
        except Exception:
            log.exception("worker loop error (database unavailable?); retrying")
        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    main()
