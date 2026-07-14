# GLP-1 Adherence Risk Model

**TL;DR:** Logistic Regression model predicting GLP-1 discontinuation by week 24, scored at the 12-week refill checkpoint. AUC-ROC in the low-to-mid 0.80s, calibrated Brier around 0.09-0.16 depending on the specific synthetic data draw (see "A note on reproducibility" below — these numbers move with the random seed and aren't a fixed property of the approach). Includes a working production layer — input validation, drift detection, rolling performance tracking, a documented retraining policy, data lineage, and a per-prediction audit trail — not just a model in a notebook. Synthetic data, calibrated against published real-world rates, and the model's accuracy on that synthetic data is a different claim from validated real-world accuracy — see "On the synthetic data" below. Framed around three groups this is useful to: health insurers and PBMs (persistence ties directly to PDC/Star ratings and spend), digital health platforms like Omada or Noom (retention is the whole business model), and value-based care groups (adherence drives the total-cost-of-care outcomes they're on the hook for). Full writeup below.

I built this to predict which GLP-1 patients are likely to stop their medication before week 24, scored at the 12-week refill mark so a care team — whether that's a PBM's clinical outreach unit, a digital health platform's coaching team, or a VBC group's care coordinators — could actually do something about it before the patient drops off entirely.

## Repo contents

| File / folder | What it is |
|---|---|
| `glp1_production_model.ipynb` | Original reference notebook: data prep, model, calibration, risk tiers, coefficients, monitoring layer, all in one place |
| `config.py` | Single source of truth — features, thresholds, retrain policy |
| `data.py` | No-leakage checkpoint feature build |
| `model.py` | Train, calibrate, risk tiers, odds-ratio explainability |
| `predict.py` | Scoring entrypoint — validation, then audit log |
| `run_pipeline.py` | End-to-end orchestration |
| `monitoring/` | Input validation, PSI drift detection (+ Evidently AI cross-check), standalone drift check, rolling performance tracking |
| `lineage/` | Data lineage log (source → transform → output) and per-prediction audit trail |
| `SECURITY.md` | HIPAA-aligned data handling notes |
| `glp1_patients_scored.csv` | Full scored cohort with risk tier assigned |
| `prediction_log.csv` / `artifacts/audit_log.csv` | Audit trail — the notebook version and the modular version |
| `chart_calibration.png`, `chart_monitoring.png` | Output charts, also embedded below |

Runs in a standard Python 3 environment: pandas, numpy, scikit-learn, matplotlib, and optionally evidently. No GPU, no special setup. The notebook is the original single-file reference implementation; everything outside it is the same logic split into a structure closer to how a company would actually run this — see "From notebook to package" below.

## Why I picked this problem

Payers and PBMs get graded on Proportion of Days Covered (PDC) — that's the actual CMS/PQA metric, not something I made up, and the industry threshold is 80%. GLP-1 dropout is a real, expensive problem right now: published persistence numbers I found range from 33% to 74% at 24 weeks depending on the study and population. That's a huge spread, which told me there was room for a model that at least ranks who's at risk, even without perfect prediction.

**Why it's worth money, not just accuracy.** GLP-1 list price runs roughly $1,000-1,300/month. In my scored cohort, the "High" risk tier has roughly a 9x actual dropout rate versus the "Low" tier — a real, large gap in this synthetic cohort. If a care team focused outreach on just that High tier and an intervention worked at even a fraction of the retention effect Omada Health reported publicly, retaining more of that group for a few extra months of therapy would be worth real money at scale. I'm deliberately not putting a specific dollar figure on that here: any such number chains together three unproven assumptions — that this synthetic risk tier holds the same way on real patients, that Omada's reported effect size would transfer to a different intervention and population, and that the retained-value math is linear — and stacking those into one clean number reads as more precise than it is. The honest version of this claim is "ranking patients by risk this cleanly is the kind of lever a payer cares about," not a specific ROI figure.

## Data

Everything here is synthetic, 10,000 patients. I didn't have access to real claims data (Optum and MarketScan are paywalled, and NIH's All of Us program takes days of identity verification to get into), so I built the synthetic generator myself and calibrated it against numbers I could actually source: Omada Health's 2025 persistence study (Chang et al., "GLP-1 Medication Persistence, a Key Component of Weight Loss") and a Cleveland Clinic retrospective cohort of about 7,900 patients (Gasoyan et al., published in *Diabetes, Obesity and Metabolism*). Correcting something I had wrong in an earlier draft: I'd cited Cleveland Clinic as the source of a ~125,000-patient figure, but that's a separate study — Truveta Inc., in collaboration with the University of Pennsylvania (Rodriguez et al., *JAMA Network Open*, 2025), using linked EHR data across 30 US health systems, unrelated to Cleveland Clinic. Both studies informed the calibration, now correctly attributed: Cleveland Clinic for the smaller cohort, Truveta/JAMA for the larger one. Worth noting on the Omada side too — that persistence analysis was 1,124 self-reported GLP-1 users (confirmed against pharmacy claims), a real but modest sample, not a massive study.

Both of those source populations are insurance-covered, prescription-based — not the cash-pay compounded/med-spa channel, which matters given the FDA's 2026 move to close bulk compounding of semaglutide and tirzepatide; that rule affects a different market than the one this model is calibrated on.

One thing I got wrong on the first pass and want to be upfront about: I initially had prior authorization approval as a flat 65% regardless of diagnosis. When I went back and checked real 2024-2025 data, diabetes-indication GLP-1s get approved around 85% of the time, obesity-indication only 29-34%. That's a huge gap I'd missed. Fixing it changed my cohort composition and bumped my model's AUC from 0.79 to 0.81, not because the model got smarter, but because the input data stopped lying to it. This is also the reason `lineage/data_lineage.py` exists in the modular version — a bug like this should be traceable, not caught by accident.

Race is deliberately excluded from the feature set — using it to route a care-coach call is a liability regardless of predictive value, and it's kept out even though it may carry some predictive signal on its own.

**On the synthetic data — being precise about what the accuracy numbers actually show.** I built the generator, then calibrated it to match published rates, then trained a model that recovers those same patterns. What the AUC number actually demonstrates is that the model correctly recovers known clinical relationships I built into the simulation — PA approval by indication, copay burden, comorbidity load. It does not demonstrate that the model generalizes to patterns I didn't design in, because there aren't any real patients here to fail to predict correctly against. The real test is running this against something like NIH's All of Us program, which is the next thing on my list for this project.

## The model

Logistic Regression, and only Logistic Regression. I tested it against Random Forest, LightGBM, and XGBoost first, and LR came out on top on AUC. I'm reporting that as "won," not as a statistically confirmed gap — the honest version is that LR is at least competitive with the tree models and clearly preferable for explainability, since every prediction traces back to a coefficient you can explain in a sentence, not a black box with 300 trees. I only reach for something more complex when the simple thing demonstrably fails, and it didn't here.

Results, from a single run against the current synthetic dataset: cohort of roughly 7,600 of the original 10,000 patients survive to be scoreable (the rest never filled a second time by week 12 — see the checkpoint-bias note below). `run_pipeline.py` prints CV AUC as a mean ± standard deviation across 5 folds, not a single point estimate, specifically so this kind of claim doesn't overstate precision.

**Checkpoint selection bias, plainly.** Patients who never refill by week 12 are dropped from the scoreable cohort entirely — meaning this model structurally cannot flag the earliest, often highest-risk dropouts: the ones who quit after fill one, before the checkpoint. This isn't a bug, it's a design constraint on what a week-12 checkpoint model can do, and it should be read as "a week-12+ monitoring tool," not "a day-one risk screen."

**On the early-gap threshold.** One of the checkpoint features, `cp_had_early_gap`, flags whether a patient had any single refill gap over 45 days within the week-12 window. That 45-day cutoff is a design choice, not a number pulled from a published study — I set it deliberately below the industry-standard 60-day gap rule used to define nonpersistence, so it functions as an earlier warning signal rather than a duplicate of that threshold. If it matched 60 days exactly, it would only fire at the same point a patient is already counted as having discontinued, which defeats the purpose of an early flag. I don't have a citation for why 45 specifically versus, say, 30 or 50 — it's a reasonable middle point, not a derived value, and I'm flagging that distinction here rather than implying otherwise. On the current run, `cp_avg_refill_gap` came out with an odds ratio above 1 — a larger average refill gap is associated with higher dropout odds, the direction you'd expect from a feature meant to catch early risk.

Explainability here is coefficient-based (odds ratios), not SHAP — SHAP is more useful for tree ensembles where the relationship between a feature and the prediction isn't already linear and interpretable. For an LR model, exponentiated coefficients already are the explanation. One caveat on reading them: these are odds ratios per standard deviation of the standardized feature, not per real-world unit — an odds ratio of 1.86 on `insurance_uninsured` doesn't mean "uninsured patients are 1.86x more likely to drop off," it means 1.86x per one-SD shift in that scaled feature. No Cox proportional hazards either: this is a binary "will they drop by week 24" question, not a time-to-event question, and adding survival analysis on top would be complexity without a corresponding question to answer.

## Calibration

AUC tells you if you're ranking people correctly. It says nothing about whether a "70% risk" score actually means 70% of those people drop out. Mine didn't, at first: the raw score was off by as much as 41 points in some deciles on the run I calibrated against. I looked at isotonic regression since that's the scikit-learn default people reach for, but decided against it — it needs a lot of calibration data and doesn't extrapolate well, and it's honestly not what most clinical risk tools use in practice. I went with decile binning instead: bucket by score, use each bucket's actual historical rate.

Where the correction actually matters, traced bin by bin: at the high end, raw scores are already close to correct — patients the model scores above ~0.85 really do drop out at a 99-100% rate, so calibration barely moves those. The real miscalibration sits in the low-to-mid range — patients scored around 0.06 actually drop out 20.7% of the time, and around 0.15 actually drop out 31.3% of the time, both roughly 3x higher than the raw score suggests. That's the range where decile binning is doing real, meaningful work, not the aggregate Brier improvement number. Because this run's cohort skews toward higher dropout overall (~63% dropped by week 24), more patients land in the already-accurate high bins, which pulls the aggregate improvement percentage down even though the correction itself is doing exactly what it should where it's needed. The takeaway I'd actually trust from this: check calibration bin-by-bin, not just the single aggregate number — the aggregate can look unimpressive while the fix is doing real work in the range that matters for triage decisions.

![Calibration: raw vs. decile-binned](chart_calibration.png)

## The monitoring layer


**Input validation** (`monitoring/input_validation.py`) rejects malformed scoring requests — out-of-range ages, negative copays, missing features — before they hit the model, and logs the rejection instead of silently predicting on garbage.

**Prediction logging** (`predict.py`) records every score alongside the inputs that produced it, so any individual decision is auditable later.

**Drift detection** (`monitoring/psi.py`, `monitoring/drift_check.py`) uses Population Stability Index (PSI), the same method used in credit-risk monitoring, to flag when the incoming patient population has shifted from what the model was trained on. I tested it against a self-injected copay shift, standing in for a real mechanism — mid-year formulary tier changes are a documented, common PBM practice, and it correctly flagged significant drift on the affected feature while leaving stable features alone. I want to be precise about what that test actually shows: it proves the PSI math fires correctly on a known, deliberately-introduced shift of a size I chose to clear the alert threshold — it doesn't by itself prove the detector would catch a real, unknown drift pattern of unspecified size in production. The hand-rolled PSI function is kept because the math should be auditable, not just imported from somewhere — but I also wired in an optional Evidently AI report as a cross-check, since that's the tool teams actually reach for day-to-day rather than reimplementing PSI themselves.

**Performance tracking** (`monitoring/performance.py`) simulates monthly batches of new outcomes and tracks AUC and Brier score on a rolling basis. When I injected gradual synthetic degradation into later months — again, a magnitude I chose to make the effect visible within six months, not derived from a published decay curve — the tracker caught it and fired the documented retraining trigger. Same caveat as above: this validates the trigger logic, not the real-world rate at which model performance would actually decay.

**Data lineage** (`lineage/data_lineage.py`) — new in the modular version. Every transform step from raw data to feature is logged: source, transformation, row count, notes. This is the piece that would have caught the PA-approval bug above as a traceable data-quality event instead of something found by chance during review.

**Audit trail** (`lineage/audit_log.py`) — new in the modular version. Every prediction (or rejection) is logged with a hash of the input rather than the raw values, plus model version, timestamp, and status — reconstructible without duplicating patient data outside the system of record. This is closer to what an actual regulator or internal auditor would ask for than a plain prediction log.

![Monitoring: performance and drift detection over time](chart_monitoring.png)

All of this runs against simulated data, since I don't have a live patient population to point it at. But the code is the same code you'd point at real traffic — this isn't pseudocode or a diagram of what monitoring would look like, it's a working implementation.



## A note on reproducibility

The exact AUC/Brier numbers move depending on which synthetic data draw you're running against — different random seeds in the generator produce cohorts with slightly different composition, which shifts the numbers by a few points. That's expected for synthetic data, but it means quoting one number to four decimal places overstates the precision. A concrete example from tracing this myself: one run had class balance skewed toward more dropouts (~63%), which pulled the aggregate calibration improvement down to +3.7% even though the bin-level correction was working exactly as intended in the low-to-mid risk range — see "Calibration" above. Aggregate summary numbers alone can be misleading between runs; check bin-level detail when the aggregate looks off. If you rerun `run_pipeline.py` and get numbers a bit different from what's quoted above, that's not a bug — it's the model behaving consistently on a different draw. `model.py`'s `split()` and `train()` use fixed `random_state` values so a given dataset file reproduces the same split and training run every time; what varies is the dataset itself if it's regenerated.

## Security and data handling

Notes on HIPAA-aligned handling live in `SECURITY.md`. Short version: no real PHI has touched this repo at any point, everything is synthetic. The document lays out what a real deployment would require — de-identification, role-based scoring access, encryption in transit/at rest, minimum-necessary feature scoping — as design intent, not a completed compliance audit.

## What I'd do next, if this were a real deployment

The model and monitoring layer above cover "build it and prove you understand how to run it." Getting from here to an actual production system would mean:

**Backtest on real claims data first.** Before this touches an actual patient, see how it would have performed retrospectively, no risk, just a sanity check against reality.

**Shadow deployment.** Score real patients in real time without anyone acting on the output yet, to prove the data pipeline itself holds up before any care decision depends on it.

**A/B test the intervention, not the model.** Randomize patients into model-guided outreach versus standard care, and measure real 24-week PDC. A model can rank people perfectly and still fail here if the outreach itself doesn't change behavior.

**Compliance and clinical sign-off**, especially for anything touching insurance/PA decisions or race-correlated features, even with race excluded from the model itself.

**Authentication and access control in front of `predict.py`**, and encryption at rest for `artifacts/`, per `SECURITY.md` — neither is implemented here since there's no real data to protect yet.

**Roll out slowly** — one region or payer contract before anything company-wide.

## Limitations, plainly

Synthetic data, not real patients. Calibrated against published rates and checked directionally against real subgroup patterns (obesity vs diabetes, high vs low copay, specialist vs non-specialist), but that's not the same as validation. Race is excluded from the model's inputs, and I checked whether income and insurance were reintroducing it as a proxy — the score gap by race came out under half a point, but I'd want to re-run that check on real data before trusting it. All of Us is the free path to real validation and it's the next thing on my list for this project.

The lineage and audit-log modules log to local CSVs for this portfolio version — a real deployment would write to an append-only store with proper access controls, not a flat file.
