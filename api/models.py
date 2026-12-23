

from sqlalchemy import (
    Column, Integer, String, Float, Text,
    DateTime, ForeignKey
)
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from api.database import Base


class InvestigationCase(Base):

    __tablename__ = "investigation_cases"

    id = Column(Integer, primary_key=True, index=True)

    case_id = Column(
        String(50),
        unique=True,
        index=True,
        nullable=False
    )

    transaction_id = Column(Integer, nullable=False)
    prediction = Column(String(20), nullable=False)
    fraud_probability = Column(Float, nullable=False)
    explanation = Column(Text, nullable=True)

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now()
    )

    notes = relationship(
        "AnalystNote",
        back_populates="case",
        cascade="all, delete-orphan"
    )


class AnalystNote(Base):

    __tablename__ = "analyst_notes"

    id = Column(Integer, primary_key=True, index=True)

    case_id = Column(
        String(50),
        ForeignKey("investigation_cases.case_id"),
        nullable=False
    )

    note = Column(Text, nullable=False)

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now()
    )

    case = relationship(
        "InvestigationCase",
        back_populates="notes"
    )
