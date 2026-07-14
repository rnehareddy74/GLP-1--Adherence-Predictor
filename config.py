"""
Central configuration. Nothing here does work — it's the single source of truth
so training, scoring, and monitoring can't silently drift apart from each other.
"""

CHECKPOINT_DAYS = 84  # week 12 — everything after this is invisible to the model at scoring time

# Early-warning refill-gap threshold. Deliberately set below the industry-standard
# 60-day nonpersistence cutoff so it functions as a warning ahead of that line,
# not a duplicate of it — not derived from a specific published source.
EARLY_GAP_THRESHOLD_DAYS = 45

FEATURES = [
    'age', 'bmi', 'gender_female',
    'region_south', 'region_midwest',
    'annual_income', 'monthly_copay', 'income_low', 'income_mid',
    'insurance_medicaid', 'insurance_medicare', 'insurance_uninsured', 'pa_approved',
    'hba1c_baseline', 'indication_obesity',
    'cv_disease', 'sleep_apnea', 'depression', 'num_comorbidities',
    'side_effect_score', 'early_weight_loss_pct',
    'drug_semaglutide', 'drug_tirzepatide',
    'starting_dose_low', 'dose_escalated',
    'prescriber_endo', 'prescriber_obesity', 'telehealth',
    'prior_glp1', 'prior_metformin',
    'cp_total_fills', 'cp_avg_refill_gap', 'cp_had_early_gap',
]
CP_COLS = ['cp_total_fills', 'cp_avg_refill_gap', 'cp_had_early_gap']
TARGET = 'dropped_by_wk24'

# Race deliberately excluded from FEATURES — using it to route a care-coach call
# is a liability regardless of predictive value.

EXPECTED_RANGES = {
    'age': (18, 100), 'bmi': (15, 80), 'monthly_copay': (0, 2000),
    'annual_income': (0, 1_000_000), 'hba1c_baseline': (4, 16),
    'side_effect_score': (0, 1), 'early_weight_loss_pct': (-10, 30),
    'cp_total_fills': (0, 20), 'cp_avg_refill_gap': (0, 365),
}

DRIFT_WATCHLIST = ['monthly_copay', 'indication_obesity', 'age', 'cp_avg_refill_gap', 'pa_approved']
PSI_MODERATE_THRESHOLD = 0.1
PSI_SIGNIFICANT_THRESHOLD = 0.25

RETRAIN_POLICY = {
    'scheduled': 'monthly, regardless of performance',
    'triggered_immediately_if': [
        'AUC-ROC drops below 0.75 on any rolling 30-day window',
        'Brier score exceeds 0.12 on any rolling 30-day window (calibrated baseline is ~0.09)',
        f'PSI exceeds {PSI_SIGNIFICANT_THRESHOLD} on any of: ' + ', '.join(DRIFT_WATCHLIST),
        'input validation rejection rate exceeds 5% of scoring requests in a day '
        '(signals an upstream data pipeline break — 5% is a judgment call for '
        '"clearly broken," not a benchmarked figure)',
    ],
    'owner': 'data science on-call',
    'rollback_plan': 'previous model version kept live for 7 days after any retrain '
                      '(a judgment call giving one full weekly cycle of validation '
                      'before fully retiring the prior version, not a derived figure); '
                      'auto-rollback if new model underperforms the outgoing one on the next validation batch',
}

MODEL_ARTIFACT_PATH = 'artifacts/model.pkl'
CALIBRATION_ARTIFACT_PATH = 'artifacts/calibration_bins.pkl'
MODEL_VERSION = 'v1.0.0'  # bump on every retrain; audit_log and lineage key off this
