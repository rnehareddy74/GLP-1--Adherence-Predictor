"""
End-to-end orchestration: load -> features -> train -> calibrate -> score ->
monitor. This is the file to run for a full pass; each stage also works
standalone via its own module for scheduled/production use
(e.g. monitoring/drift_check.py on a daily cron, separate from training).
"""
import numpy as np
import pandas as pd

from config import FEATURES
import data
import model as model_lib
from monitoring.performance import rolling_performance, check_retrain_needed
from monitoring.drift_check import run as run_drift_check, print_report
from predict import score_and_log


def main():
    patients, refills = data.load_raw()
    df = data.build_checkpoint_features(patients, refills)
    print(f'Patients scored at week-12 checkpoint: {len(df):,} of {len(patients):,} total')

    X_train, X_test, y_train, y_test = model_lib.split(df)
    model = model_lib.train(X_train, y_train)
    metrics = model_lib.evaluate(model, df[FEATURES], df['dropped_by_wk24'], X_test, y_test)
    print(f'AUC-ROC: {metrics["auc"]:.3f}  CV AUC: {metrics["cv_auc"]:.3f} ± {metrics["cv_auc_std"]:.3f}')

    calibrate, bin_edges, bin_rate_map = model_lib.fit_calibration(model, X_train, y_train)
    cal_report = model_lib.calibration_report(y_test, metrics['raw_proba_test'], calibrate)
    print(f'Brier: raw={cal_report["brier_raw"]:.3f} -> calibrated={cal_report["brier_cal"]:.3f} '
          f'({cal_report["improvement_pct"]:+.1f}%)')

    df_scored = model_lib.assign_risk_tiers(df, model, calibrate, df[FEATURES])
    print(model_lib.odds_ratios(model).head(8).round(3))

    # demo scoring batch, wired through validation + audit log
    for i in range(20):
        score_and_log(X_test.iloc[i].to_dict(), int(df_scored.iloc[i]['patient_id']), model, calibrate)

    # Stress-test the drift detector against a simulated mid-year formulary tier
    # change — plans can and do reprice mid-year with notice, and real cases of
    # promised copays jumping several-fold after a formulary exclusion or
    # repricing event are documented (see README, "The monitoring layer").
    # The 1.6x multiplier here is an illustrative stress-test value chosen to
    # clear the PSI significant-drift threshold for this demo — it is NOT
    # drawn from a specific published copay-change statistic. This proves the
    # PSI math correctly fires on a known, self-injected shift; it does not by
    # itself prove the detector would catch an unknown real-world drift
    # pattern of unspecified size.
    np.random.seed(7)
    drifted_batch = X_test.copy()
    drifted_batch['monthly_copay'] = drifted_batch['monthly_copay'] * 1.6
    drift_result = run_drift_check(X_train, drifted_batch, use_evidently=True)
    print_report(drift_result)

    # rolling performance + retrain decision
    perf = rolling_performance(X_test, y_test, model, calibrate)
    latest = perf[-1]
    decision = check_retrain_needed(latest['auc'], latest['brier'],
                                     max_psi=max(r['psi'] for r in drift_result['psi']))
    print(f'\nRetrain needed: {decision["retrain_needed"]}  reasons={decision["reasons"]}')

    df_scored.to_csv('glp1_patients_scored.csv', index=False)
    print('\nSaved: glp1_patients_scored.csv, artifacts/audit_log.csv, artifacts/data_lineage.csv')


if __name__ == '__main__':
    main()
