"""
Monitoring 2 — Prediction Logging (scoring entrypoint)
Every score gets validated, logged to the immutable audit trail, and returned.
"""
from config import FEATURES
import pandas as pd

from monitoring.input_validation import validate_input
from lineage.audit_log import log_prediction


def score_and_log(row: dict, patient_id, model, calibrate) -> float | None:
    errors = validate_input(row)
    if errors:
        log_prediction(patient_id, row, status='REJECTED', errors=errors)
        return None
    x = pd.DataFrame([row])[FEATURES]
    raw = model.predict_proba(x)[:, 1][0]
    cal = calibrate([raw])[0]
    log_prediction(patient_id, row, status='SCORED', score=cal)
    return float(cal)
