# COMPAS fairness audit using AI Fairness 360
# Save this as compas_fairness_audit.ipynb (cells) or compas_audit.py (script with minor adjustments)

# 1) Install packages if needed (uncomment if running in a fresh env)
# !pip install aif360 pandas matplotlib scikit-learn

from aif360.datasets import CompasDataset
from aif360.metrics import BinaryLabelDatasetMetric, ClassificationMetric
from aif360.algorithms.preprocessing import Reweighing
from aif360.algorithms.inprocessing import PrejudiceRemover
from aif360.algorithms.postprocessing import RejectOptionClassification
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# 1. Load COMPAS dataset (provided by aif360)
data = CompasDataset()

# 2. Convert to pandas for quick glance
df = data.convert_to_dataframe()[0]
print("Dataset shape:", df.shape)
print(df.head())

# 3. Specify protected attribute and privileged class
protected_attribute = 'race'
privileged_groups = [{'race': 'Caucasian'}]    # AIF360 uses actual string values here
unprivileged_groups = [{'race': 'African-American'}]

# 4. Create train/test split of BinaryLabelDataset
train, test = data.split([0.7], shuffle=True)

# 5. Compute dataset metrics
metric_train = BinaryLabelDatasetMetric(train, unprivileged_groups=unprivileged_groups, privileged_groups=privileged_groups)
print("Mean label (train):", metric_train.mean_label())
print("Difference in mean outcomes (priv - unpriv):", metric_train.difference())

# 6. Baseline classifier: logistic regression on original features
# Convert aif360 BinaryLabelDataset to X, y arrays for sklearn
X_train = train.features
y_train = train.labels.ravel()
X_test = test.features
y_test = test.labels.ravel()

# Standardize features
scaler = StandardScaler()
clf = LogisticRegression(max_iter=1000, solver='lbfgs')
pipeline = Pipeline([('scaler', scaler), ('clf', clf)])
pipeline.fit(X_train, y_train)

# Predictions and wrap back into BinaryLabelDataset for fairness metrics
y_pred = pipeline.predict(X_test)
# create a copy of the test dataset and replace labels with predictions
test_pred = test.copy()
test_pred.labels = y_pred.reshape(-1,1)

# 7. Compute classification metrics for fairness
classified_metric = ClassificationMetric(test, test_pred, unprivileged_groups=unprivileged_groups, privileged_groups=privileged_groups)
fpr_priv = classified_metric.false_positive_rate(privileged=True)
fpr_unpriv = classified_metric.false_positive_rate(privileged=False)
fnr_priv = classified_metric.false_negative_rate(privileged=True)
fnr_unpriv = classified_metric.false_negative_rate(privileged=False)

print("FPR (privileged):", fpr_priv)
print("FPR (unprivileged):", fpr_unpriv)
print("FPR difference (unpriv - priv):", fpr_unpriv - fpr_priv)
print("FNR difference (unpriv - priv):", fnr_unpriv - fnr_priv)

# 8. Visualize disparities: bar chart of FPR and FNR by group
groups = ['Privileged (Caucasian)', 'Unprivileged (African-American)']
fprs = [fpr_priv, fpr_unpriv]
fnrs = [fnr_priv, fnr_unpriv]

x = np.arange(len(groups))
width = 0.35

fig, ax = plt.subplots()
ax.bar(x - width/2, fprs, width, label='FPR')
ax.bar(x + width/2, fnrs, width, label='FNR')
ax.set_ylabel('Rate')
ax.set_title('False Positive/Negative Rates by Race')
ax.set_xticks(x)
ax.set_xticklabels(groups, rotation=25)
ax.legend()
plt.tight_layout()
plt.show()

# 9. Apply a simple fairness mitigation: Reweighing (preprocessing)
rw = Reweighing(unprivileged_groups=unprivileged_groups, privileged_groups=privileged_groups)
rw.fit(train)
train_transf = rw.transform(train)

# Train classifier on reweighed data using sample weights from instance_weights
X_tr = train_transf.features
y_tr = train_transf.labels.ravel()
sample_weights = train_transf.instance_weights

pipeline_rw = Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(max_iter=1000))])
pipeline_rw.fit(X_tr, y_tr, clf__sample_weight=sample_weights if hasattr(pipeline_rw.named_steps['clf'], 'fit') else None)

# Evaluate reweighed model
y_pred_rw = pipeline_rw.predict(X_test)
test_pred_rw = test.copy()
test_pred_rw.labels = y_pred_rw.reshape(-1,1)

classified_metric_rw = ClassificationMetric(test, test_pred_rw, unprivileged_groups=unprivileged_groups, privileged_groups=privileged_groups)
print("After Reweighing - FPR difference (unpriv - priv):", classified_metric_rw.false_positive_rate_difference())
print("After Reweighing - Equal opportunity difference:", classified_metric_rw.equal_opportunity_difference())

# 10. Visualize pre/post mitigation FPR difference
orig_fpr_diff = classified_metric.false_positive_rate_difference()
rw_fpr_diff = classified_metric_rw.false_positive_rate_difference()
labels = ['Original', 'Reweighing']
vals = [orig_fpr_diff, rw_fpr_diff]

plt.figure()
plt.bar(labels, vals)
plt.ylabel('FPR difference (unpriv - priv)')
plt.title('Change in FPR difference after Reweighing')
plt.axhline(0, color='black', linewidth=0.8)
plt.tight_layout()
plt.show()
