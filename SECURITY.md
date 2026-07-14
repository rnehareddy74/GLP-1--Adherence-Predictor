# Security & HIPAA Posture

This repo runs on synthetic data only. No real PHI has ever touched this codebase.
The notes below describe what production deployment on real patient data would
require — they document the design intent, not a completed compliance audit.

## Data
- No real PHI in this repo, its history, or any generated artifact.
- If pointed at real data: de-identification required before ingestion, either
  Safe Harbor (18 identifiers removed) or Expert Determination under HIPAA
  §164.514.
- Minimum necessary principle: `config.FEATURES` is the single allow-list the
  model sees — no free-text notes, no identifiers beyond `patient_id`, no
  fields outside what's predictive.
- Race deliberately excluded from `FEATURES` (see `config.py`) — kept out even
  though it may carry predictive signal.

## Access & transport
- Scoring access should be role-based: only authenticated care-coordination
  services call `predict.score_and_log`, not end users directly.
- Encryption in transit (TLS) and at rest required for any real deployment;
  not applicable to this repo since no real data is stored.

## Audit & accountability
- `lineage/audit_log.py` — every prediction (or rejection) is logged with a
  hash of the input, not the raw values, so the log is reconstructible
  without duplicating patient data outside the system of record.
- `lineage/data_lineage.py` — every transform step from raw data to feature is
  logged, so any downstream number can be traced back to its source.
- `config.MODEL_VERSION` is stamped on every audit row — required for anyone
  investigating a specific historical prediction to know which model made it.

## Known gap vs. a real deployment
- No authentication/authorization layer implemented here (would sit in front
  of `predict.py` in a real service).
- No encryption-at-rest implementation (would apply to `artifacts/` in a real
  deployment; not needed here since the data is synthetic).
