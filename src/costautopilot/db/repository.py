import hashlib
import logging
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from sqlalchemy import create_engine, func
from sqlalchemy.orm import Session, sessionmaker

from costautopilot.config import DB_PATH
from costautopilot.db.models import Base, RequestLog

logger = logging.getLogger(__name__)


class RequestRepository:
    def __init__(self, db_path: str | None = None) -> None:
        self._engine = create_engine(f"sqlite:///{db_path or DB_PATH}")
        Base.metadata.create_all(self._engine)
        self._Session = sessionmaker(bind=self._engine)

    def _session(self) -> Session:
        return self._Session()

    def log_request(self, record: RequestLog) -> int:
        with self._session() as session:
            session.add(record)
            session.commit()
            return record.id

    def bulk_log(self, records: list[RequestLog]) -> None:
        with self._session() as session:
            session.add_all(records)
            session.commit()

    def query(
        self,
        days: int | None = None,
        tier: int | None = None,
        limit: int = 100,
    ) -> Sequence[RequestLog]:
        with self._session() as session:
            q = session.query(RequestLog)
            if days is not None:
                cutoff = datetime.now(UTC) - timedelta(days=days)
                q = q.filter(RequestLog.timestamp >= cutoff)
            if tier is not None:
                q = q.filter(RequestLog.complexity_tier == tier)
            return q.order_by(RequestLog.timestamp.desc()).limit(limit).all()

    def cost_summary(self, days: int | None = None) -> dict:
        with self._session() as session:
            q = session.query(
                func.sum(RequestLog.cost).label("total_cost"),
                func.count(RequestLog.id).label("total_requests"),
                func.avg(RequestLog.latency_ms).label("avg_latency_ms"),
                func.avg(RequestLog.quality_score).label("avg_quality"),
                func.sum(RequestLog.escalated).label("total_escalations"),
                func.sum(RequestLog.total_tokens).label("total_tokens"),
            )
            if days is not None:
                cutoff = datetime.now(UTC) - timedelta(days=days)
                q = q.filter(RequestLog.timestamp >= cutoff)
            row = q.first()
            return {
                "total_cost": round(row.total_cost or 0, 6),
                "total_requests": row.total_requests or 0,
                "avg_latency_ms": round(row.avg_latency_ms or 0, 2),
                "avg_quality": round(row.avg_quality or 0, 3),
                "total_escalations": row.total_escalations or 0,
                "total_tokens": row.total_tokens or 0,
            }

    def routing_distribution(self, days: int | None = None) -> list[dict]:
        with self._session() as session:
            q = session.query(
                RequestLog.routed_model,
                func.count(RequestLog.id).label("count"),
                func.sum(RequestLog.cost).label("total_cost"),
            ).group_by(RequestLog.routed_model)
            if days is not None:
                cutoff = datetime.now(UTC) - timedelta(days=days)
                q = q.filter(RequestLog.timestamp >= cutoff)
            return [
                {
                    "model": row.routed_model,
                    "count": row.count,
                    "total_cost": round(row.total_cost or 0, 6),
                }
                for row in q.all()
            ]

    def escalation_rate(self, days: int | None = None) -> float:
        with self._session() as session:
            q = session.query(
                func.count(RequestLog.id).label("total"),
                func.sum(RequestLog.escalated).label("escalations"),
            )
            if days is not None:
                cutoff = datetime.now(UTC) - timedelta(days=days)
                q = q.filter(RequestLog.timestamp >= cutoff)
            row = q.first()
            total = row.total or 0
            if total == 0:
                return 0.0
            return round((row.escalations or 0) / total, 4)

    def quality_distribution(self, days: int | None = None) -> list[dict]:
        with self._session() as session:
            q = session.query(
                RequestLog.quality_score,
                func.count(RequestLog.id).label("count"),
            ).filter(RequestLog.quality_score.isnot(None))
            if days is not None:
                cutoff = datetime.now(UTC) - timedelta(days=days)
                q = q.filter(RequestLog.timestamp >= cutoff)
            q = q.group_by(RequestLog.quality_score)
            return [{"score": row.quality_score, "count": row.count} for row in q.all()]

    @staticmethod
    def hash_prompt(prompt: str) -> str:
        return hashlib.sha256(prompt.encode()).hexdigest()
