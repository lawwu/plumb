# Model card: churn

- **Use:** weekly outreach list for customers likely to cancel within 90 days.
- **Model:** gradient-boosted trees (scikit-learn HistGradientBoosting), retrained weekly.
- **Training data:** customers who signed up before the cutoff; evaluated on later signups.
- **Primary metric:** ROC AUC on the held-out later period; export gate 0.70.
- **Slices reviewed:** region, plan; age band checked for even quality, not used as a feature.
- **Rollback:** the previous model version stays in `models/previous.joblib`; see docs/rollout.md.
