# End-of-Turn Detection: Experiment Run Log

## Run 1: Silence-Only Baseline (Control)
* **English Score:** Mean response delay 1600 milliseconds @ <= 5% interrupted turns (Area Under the Curve: 0.514)
* **Hindi Score:** Mean response delay 850 milliseconds @ <= 5% interrupted turns (Area Under the Curve: 0.501)
* **What changed and why:** Executed `baseline.py` to establish the target baseline latency where every silence pause is treated unconditionally as an end-of-turn event (`p_eot = 1.0`).

## Run 2: 28-Feature Causal Prosodic Pipeline with Linear Control (`--model logreg`)
* **English Score:** Mean response delay approximately 1550 milliseconds @ <= 5% interrupted turns (Held-out Area Under the Curve: approximately 0.550)
* **Hindi Score:** Mean response delay approximately 850 milliseconds @ <= 5% interrupted turns (Held-out Area Under the Curve: approximately 0.530)
* **What changed and why:** Replaced the 3-feature starter with a 28-dimensional causal feature vector capturing energy decay, fundamental frequency pitch slope, voiced ratio, and spectral shape strictly before `pause_start`. Tested with Logistic Regression to evaluate linear separability.

## Run 3: Non-Linear Gradient Boosting and Out-Of-Fold Validation (`--model hgb`)
* **English Score:** Mean response delay 1416 milliseconds @ <= 5% interrupted turns (5-fold Out-Of-Fold Area Under the Curve: 0.497)
* **Hindi Score:** Mean response delay 857 milliseconds @ <= 5% interrupted turns (Zero-shot test Area Under the Curve: 0.629)
* **What changed and why:** Swapped linear regression for `HistGradientBoostingClassifier` to natively handle undefined or 0.0 pitch on unvoiced frames and capture feature interactions. Implemented 5-fold Out-Of-Fold cross-validation (`GroupKFold`) to eliminate decision tree memorization on training data and generate honest ranking probabilities for `score.py`'s threshold sweep.

## Run 4: Regularized Random Forest (`--model rf`) — Best Operating Point
* **English Score:** Mean response delay 1392 milliseconds @ <= 5% interrupted turns (5-fold Out-Of-Fold Area Under the Curve: 0.513)
* **Hindi Score:** Mean response delay 850 milliseconds @ <= 5% interrupted turns (Zero-shot test Area Under the Curve: 0.623)
* **What changed and why:** Deployed a regularized `RandomForestClassifier` (`max_depth=3`, `min_samples_leaf=10`, `n_estimators=200`) to prevent overfitting on the 248-row dataset. This achieved our best English conversational latency—reducing wait time by 208 milliseconds over the baseline (1392 milliseconds versus 1600 milliseconds)—while matching the 850 milliseconds Hindi latency floor and boosting zero-shot cross-lingual ranking accuracy by +24.4 percent (Area Under the Curve 0.623 versus 0.501).
