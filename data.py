"""
Load raw patient/refill data and build the week-12 checkpoint feature set.
No PHI: this pipeline is designed to run on synthetic or de-identified data only —
see SECURITY.md before pointing it at anything else.
"""
import pandas as pd

from config import CHECKPOINT_DAYS, CP_COLS, EARLY_GAP_THRESHOLD_DAYS
from lineage.data_lineage import log_transform


def load_raw(patients_path='glp1_synthetic_patients.csv', refills_path='glp1_synthetic_refills.csv'):
    patients = pd.read_csv(patients_path)
    refills = pd.read_csv(refills_path)
    refills['fill_date'] = pd.to_datetime(refills['fill_date'])
    log_transform('load_raw', inputs=[patients_path, refills_path],
                   output='patients_raw+refills_raw', rows_out=len(patients))
    return patients, refills


def _checkpoint_stats(g):
    g = g.sort_values('fill_date')
    gaps = g['fill_date'].diff().dt.days.dropna()
    return pd.Series({
        'cp_total_fills': len(g),
        'cp_avg_refill_gap': gaps.mean() if len(gaps) > 0 else 60.0,
        'cp_had_early_gap': int((gaps > EARLY_GAP_THRESHOLD_DAYS).any()) if len(gaps) > 0 else 0,
    })


def build_checkpoint_features(patients: pd.DataFrame, refills: pd.DataFrame) -> pd.DataFrame:
    """No-leakage feature build: only fills within CHECKPOINT_DAYS of a patient's first fill
    are visible. Everything after that is invisible to the model at scoring time."""
    first_fill = (refills.groupby('patient_id')['fill_date'].min()
                  .reset_index().rename(columns={'fill_date': 'first_fill_date'}))
    r2 = refills.merge(first_fill, on='patient_id')
    r2['days_since_first'] = (r2['fill_date'] - r2['first_fill_date']).dt.days
    cp = r2[r2['days_since_first'] <= CHECKPOINT_DAYS].copy()

    cp_features = (cp.groupby('patient_id', group_keys=False)
                   .apply(_checkpoint_stats, include_groups=False).reset_index())

    df = patients.merge(cp_features, on='patient_id', how='inner')
    df[CP_COLS] = df[CP_COLS].fillna(0)

    log_transform('build_checkpoint_features',
                   inputs=['patients_raw', 'refills_raw'],
                   output='df_checkpoint', rows_out=len(df),
                   notes=f'checkpoint={CHECKPOINT_DAYS}d, no-leakage filter applied')
    return df
