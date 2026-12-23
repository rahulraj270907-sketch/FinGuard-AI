
import uuid

from sqlalchemy.orm import Session
from api.models import InvestigationCase, AnalystNote


def create_case(
    db: Session,
    transaction_id: int,
    prediction: str,
    fraud_probability: float,
    explanation: str
):

    case_id = str(uuid.uuid4())[:8]

    case = InvestigationCase(
        case_id=case_id,
        transaction_id=transaction_id,
        prediction=prediction,
        fraud_probability=fraud_probability,
        explanation=explanation
    )

    db.add(case)
    db.commit()
    db.refresh(case)

    return case


def get_case(db: Session, case_id: str):

    return (
        db.query(InvestigationCase)
        .filter(InvestigationCase.case_id == case_id)
        .first()
    )


def add_note(db: Session, case_id: str, note_text: str):

    case = get_case(db, case_id)

    if case is None:
        return None

    note = AnalystNote(
        case_id=case_id,
        note=note_text
    )

    db.add(note)
    db.commit()
    db.refresh(note)

    return note


def get_all_cases(db: Session):

    return db.query(InvestigationCase).all()
