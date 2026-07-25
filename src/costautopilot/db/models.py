from datetime import datetime

from sqlalchemy import Column, DateTime, Float, Index, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass


class RequestLog(Base):
    __tablename__ = "request_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, nullable=False, default=datetime.utcnow, index=True)
    prompt_hash = Column(String(64), nullable=False, index=True)
    prompt_preview = Column(Text, default="")
    complexity_tier = Column(Integer, nullable=False)
    routed_provider = Column(String(64), nullable=False)
    routed_model = Column(String(128), nullable=False)
    input_tokens = Column(Integer, default=0)
    output_tokens = Column(Integer, default=0)
    total_tokens = Column(Integer, default=0)
    cost = Column(Float, default=0.0)
    latency_ms = Column(Float, default=0.0)
    quality_score = Column(Float, nullable=True)
    escalated = Column(Integer, default=0)
    escalation_model = Column(String(128), nullable=True)
    escalation_cost_delta = Column(Float, nullable=True)

    __table_args__ = (
        Index("idx_timestamp_tier", "timestamp", "complexity_tier"),
        Index("idx_model_cost", "routed_model", "cost"),
    )
