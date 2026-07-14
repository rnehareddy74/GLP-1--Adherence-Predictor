"""
Train the logistic regression, calibrate it with decile binning, and derive
risk tiers + odds-ratio explainability. Deliberately one model, kept simple —
see README for why a multi-model bake-off isn't the right tool here.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.calibration import calibration_curve

from config import FEATURES, TARGET


def split(df: pd.DataFrame, test_size=0.2, random_state=42):
    X, y = df[FEATURES], df[TARGET]
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def train(X_train, y_train) -> Pipeline:
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)),
    ])
    model.fit(X_train, y_train)
    return model


def evaluate(model, X, y, X_test, y_test):
    proba_test = model.predict_proba(X_test)[:, 1]
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='roc_auc')
    return {
        'auc': roc_auc_score(y_test, proba_test),
        'pr_auc': average_precision_score(y_test, proba_test),
        'cv_auc': cv_scores.mean(),
        'cv_auc_std': cv_scores.std(),
        'raw_proba_test': proba_test,
    }


def fit_calibration(model, X_train, y_train, n_bins=10):
    """Decile-binned calibration — production-standard, auditable. Returns a
    calibrate() closure plus the bin edges/rate map so they can be persisted."""
    train_scores = model.predict_proba(X_train)[:, 1]
    bin_edges = np.quantile(train_scores, np.linspace(0, 1, n_bins + 1))
    bin_edges[0], bin_edges[-1] = 0.0, 1.0
    bin_edges = np.unique(bin_edges)
    train_bins = pd.cut(train_scores, bins=bin_edges, include_lowest=True)
    bin_rate_map = pd.Series(y_train.values, index=train_bins).groupby(level=0, observed=True).mean()

    def calibrate(scores):
        scores = pd.Series(scores)
        bins = pd.cut(scores, bins=bin_edges, include_lowest=True)
        mapped = bins.map(bin_rate_map).astype(float)
        return mapped.fillna(scores).values

    return calibrate, bin_edges, bin_rate_map


def calibration_report(y_test, raw_proba_test, calibrate, n_bins=10):
    brier_raw = brier_score_loss(y_test, raw_proba_test)
    cal_proba_test = calibrate(raw_proba_test)
    brier_cal = brier_score_loss(y_test, cal_proba_test)
    prob_true_raw, prob_pred_raw = calibration_curve(y_test, raw_proba_test, n_bins=n_bins)
    prob_true_cal, prob_pred_cal = calibration_curve(y_test, cal_proba_test, n_bins=n_bins)
    return {
        'brier_raw': brier_raw, 'brier_cal': brier_cal,
        'improvement_pct': (brier_raw - brier_cal) / brier_raw * 100,
        'curves': {'raw': (prob_pred_raw, prob_true_raw), 'cal': (prob_pred_cal, prob_true_cal)},
    }


def assign_risk_tiers(df: pd.DataFrame, model, calibrate, X: pd.DataFrame) -> pd.DataFrame:
    df_scored = df.copy()
    full_raw = model.predict_proba(X)[:, 1]
    df_scored['risk_score'] = calibrate(full_raw).round(3)

    # Tier cuts at the 40th/70th/90th percentiles: a judgment call sized so "Critical"
    # flags roughly the top 10% for outreach capacity reasons, not derived from a
    # cost-benefit or capacity analysis — revisit against actual care-team bandwidth.
    low_t, mid_t, high_t = np.percentile(df_scored['risk_score'], [40, 70, 90])
    bins = sorted(set([0, low_t, mid_t, high_t, 1.0]))
    df_scored['risk_tier'] = pd.cut(
        df_scored['risk_score'], bins=bins,
        labels=['Low', 'Medium', 'High', 'Critical'][:len(bins) - 1], include_lowest=True)
    return df_scored


def odds_ratios(model) -> pd.Series:
    """Explainability layer for the LR model — no SHAP needed, coefficients are
    already interpretable. exp(coef) = odds ratio per unit of a standardized feature."""
    coefs = model.named_steps['clf'].coef_[0]
    return pd.Series(np.exp(coefs), index=FEATURES).sort_values(ascending=False)
