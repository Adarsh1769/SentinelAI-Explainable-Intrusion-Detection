# SentinelAI-Explainable-Intrusion-Detection

# SentinelAI – Explainable AI-Based Cyber Threat Detection System

SentinelAI is a work-in-progress Python and Streamlit application for exploring
network intrusion datasets, training machine-learning classifiers, explaining
predictions, and recording security alerts. It is not a guaranteed or real-time
intrusion prevention system.

## Primary dataset: CICIDS2017

The primary supported dataset is **CICIDS2017**, published by the Canadian
Institute for Cybersecurity at the University of New Brunswick (UNB).

- Official page: https://www.unb.ca/cic/datasets/ids-2017.html
- Official download form: http://cicresearch.ca/CICDataset/CIC-IDS-2017/
- Dataset contents: raw PCAPs, generated traffic profiles, labeled flow records,
  and `MachineLearningCSV.zip` for machine-learning use.
- License/usage: the official CIC page states that the dataset is publicly
  available for researchers and requires citation of the related CICIDS2017
  paper when used.
- CICFlowMeter features: the official dataset overview describes more than 80
  extracted flow features. The eight `MachineLearningCSV` files checked in this
  workspace each contain 78 feature columns plus the `Label` target.

Paper citation:

> Iman Sharafaldin, Arash Habibi Lashkari, and Ali A. Ghorbani,
> "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic
> Characterization," ICISSP 2018.

Only real CICIDS2017 records should be used for real model training. Dataset
files are intentionally excluded from Git. The first implementation supports
the standard CICIDS2017 label column name `Label`. The dashboard and training
code are being designed to accept another label name for compatible datasets.

## Dataset download on Windows

1. Open https://www.unb.ca/cic/datasets/ids-2017.html.
2. Use **Download this dataset** to open the official CIC download form.
3. Complete the form and download `MachineLearningCSV.zip`.
4. Place the extracted CSV files in `data/raw/`:

```powershell
New-Item -ItemType Directory -Force data\raw
Expand-Archive -Path "$env:USERPROFILE\Downloads\MachineLearningCSV.zip" `
  -DestinationPath data\raw
```

The exact downloaded filename or mirrors may change. Download only from the
official UNB/CIC source or an official redistribution link listed by CIC.

## Windows setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks virtual-environment activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## Preprocessing and label handling

`src/data_loader.py` loads and validates CSV files, normalizes column names,
reports column types and missing values, removes infinite values, and rejects
invalid targets or unsupported structures. It does not download or fabricate
data.

`src/preprocessing.py` separates the configurable target column before any
transformation, performs a stratified train/test split with a fixed seed, and
fits numeric/categorical preprocessing only on training data. Numeric features
use median imputation and standard scaling. Categorical features use most-
frequent imputation and one-hot encoding. Unknown prediction categories are
ignored safely with `handle_unknown="ignore"`.

No processed features are reused until the training pipeline is fitted. This
prevents test records and future uploaded records from leaking into fitted
statistics.

Target rows with missing or whitespace-only labels are removed before labels
are converted to strings. Leading/trailing whitespace is stripped; label
capitalization and other source text are preserved. In the official
WebAttacks CSV, the observed labels include the Unicode replacement character
`�` (for example, `Web Attack � XSS`). SentinelAI preserves these original
values and does not guess the intended text.

`load_cicids2017_dataset` validates normalized column schemas before combining
the daily CSV files. Exact duplicate rows are removed from the combined
in-memory dataset before splitting, to reduce train/test leakage; original CSVs
are never edited. Duplicate counts are included in the training report.

## Phase 3 model training

Train and compare Random Forest and Logistic Regression with:

```powershell
python -m src.train_model
```

By default, the script combines all compatible CSVs in `data/raw/`, removes
exact duplicates, then uses a reproducible stratified sample of at most 200,000
real records to keep memory use manageable. All records from classes with at
most 1,000 records are retained in that sample. Increase the cap or set it to
zero to use all combined rows:

```powershell
python -m src.train_model --max-rows 500000
python -m src.train_model --max-rows 0
python -m src.train_model --target-column Label
```

The script reports file row contributions and full post-cleaning class support.
It uses a stratified holdout test set and a separate validation split from the
training pool. Models are compared using validation macro F1 (weighted F1 is a
tie-breaker); the test set is not used for model selection. Only the selected
model is evaluated on the final test set.

Both classifiers use `class_weight="balanced"`. Exact duplicates are removed
before splitting. Classes with one record are retained in training only and
reported as unavailable for independent holdout evaluation. Other rare classes
are stratified where feasible. Per-class metrics include support; classes with
zero support are marked unevaluated. Macro metrics are calculated across classes
present in the evaluation split, while weighted metrics reflect its class
support. A capped sample changes the natural class proportions and should be
considered when interpreting its test metrics.

The fitted preprocessing and classifier are saved together as
`models/sentinelai_best_model.joblib`; actual evaluation and dataset statistics
are written to `artifacts/training_results.json`. Both paths are ignored by Git.
The saved model is reloaded and checked against a prediction before training is
reported as successful.

Important training options:

```powershell
python -m src.train_model --help
python -m src.train_model --max-rows 200000 --rf-estimators 100 --rf-max-depth 20 --logistic-max-iter 1000
```

### Recorded run (CICIDS2017)

The following values are from a real run in this workspace, not hard-coded
metrics. All eight daily CSVs contributed **2,830,743 source rows**. Exact
duplicate rows were removed before splitting (**308,381 removed**), leaving
**2,522,362 rows** across 79 columns, with `Label` and 78 features. All 15
source label values (BENIGN plus 14 attack categories) remained present after
cleaning. The capped modeling sample was 200,000 real records, with all
observations retained for classes having at most 1,000 records.

| Model | Validation accuracy | Validation macro F1 | Validation weighted F1 | Validation ROC-AUC (OvR macro) |
|---|---:|---:|---:|---:|
| Random Forest | 0.9948 | 0.8406 | 0.9954 | 0.9996 |
| Logistic Regression | 0.8261 | 0.4786 | 0.8787 | 0.9943 |

Random Forest was selected using validation macro F1. On the untouched
40,000-record holdout test set it achieved accuracy **0.9940**, macro precision
**0.8849**, macro recall **0.8327**, macro F1 **0.8224**, weighted precision
**0.9966**, weighted recall **0.9940**, weighted F1 **0.9951**, and macro OvR
ROC-AUC **0.9994**.

Per-class cleaned dataset and holdout metrics (P = precision, R = recall, F1
is the class F1):

| Class | Cleaned dataset support | Test support | P | R | F1 |
|---|---:|---:|---:|---:|---:|
| BENIGN | 2,096,484 | 33,135 | 0.9985 | 0.9951 | 0.9968 |
| Bot | 1,953 | 31 | 0.1455 | 0.7742 | 0.2449 |
| DDoS | 128,016 | 2,024 | 0.9995 | 0.9965 | 0.9980 |
| DoS GoldenEye | 10,286 | 163 | 0.9817 | 0.9877 | 0.9847 |
| DoS Hulk | 172,849 | 2,732 | 0.9971 | 0.9938 | 0.9954 |
| DoS Slowhttptest | 5,228 | 83 | 0.9878 | 0.9759 | 0.9818 |
| DoS slowloris | 5,385 | 85 | 1.0000 | 1.0000 | 1.0000 |
| FTP-Patator | 5,933 | 94 | 1.0000 | 1.0000 | 1.0000 |
| Heartbleed | 11 | 2 | 1.0000 | 1.0000 | 1.0000 |
| Infiltration | 36 | 7 | 1.0000 | 0.5714 | 0.7273 |
| PortScan | 90,819 | 1,436 | 0.9924 | 0.9986 | 0.9955 |
| SSH-Patator | 3,219 | 51 | 1.0000 | 0.9020 | 0.9485 |
| Web Attack � Brute Force | 1,470 | 23 | 0.3333 | 0.1304 | 0.1875 |
| Web Attack � Sql Injection | 21 | 4 | 1.0000 | 0.2500 | 0.4000 |
| Web Attack � XSS | 652 | 130 | 0.8380 | 0.9154 | 0.8750 |

Some attack classes have very small holdout support, so their scores are
uncertain and should not be read as reliable evidence of generalization. In
particular, the high Heartbleed score is based on only two test records, while
Bot and Web Attack Brute Force have low F1. The very high weighted F1 and
accuracy are strongly influenced by BENIGN traffic; macro and per-class values
show the weaker minority-class behavior. Logistic Regression converged after
478 iterations in this recorded run. These are dataset-split results, not
real-world detection guarantees.

## Phase 4 prediction and severity

The trained pipeline can predict one record or a CSV:

```powershell
python -c "from src.prediction import predict_csv; r = predict_csv('data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv', chunksize=5000); print(r.processed_records, r.successful_predictions, r.prediction_failures)"
```

Provide every feature name expected by the saved model (78 for this artifact).
Feature columns are reordered to the fitted order. Extra columns, including an
optional `Label`, are ignored as model inputs; required features cannot be
omitted. Numeric fields must be numeric or missing. Missing values and
infinities flow through the saved training-fitted imputer. Invalid numeric text
is reported as an error rather than silently treated as a valid value.

For an uploaded CSV, use `predict_csv(path, chunksize=5000)` from
`src.prediction`. It returns the original columns plus `sentinelai_*` prediction
columns, success/failure counts, and row-level errors. `iter_predict_csv(...)`
is available for consumers that need to process and export chunks incrementally
instead of holding the full output DataFrame in memory. Row order is preserved.

The reported confidence is the saved classifier's probability for its selected
class. It is an uncalibrated model output, not a calibrated real-world
probability that an attack occurred. Every prediction is a model inference, not
a confirmed incident.

Severity is a transparent triage heuristic in `src/threat_scoring.py`. The
default policy uses configurable category baseline scores, adds at most 10
points based on model confidence, then applies score thresholds: LOW below 25,
MEDIUM 25–49, HIGH 50–74, and CRITICAL 75 or above. BENIGN predictions always
receive LOW with score 0 and are explicitly not incidents. The category
baselines (for example DDoS/DoS 70, PortScan 40, and unknown malicious labels
50) are editable prioritization defaults based on broad family names; they are
not claims about the impact of a specific flow and are not validated security
risk measurements. Operators should tune them for their environment and treat
the severity only as an investigation aid.

## Phase 5 SHAP explanations

SHAP (SHapley Additive exPlanations) attributes a model output to input features
by comparing predictions over feature coalitions. SentinelAI uses
`shap.TreeExplainer` with the already-trained Random Forest classifier; it does
not retrain or modify the model. The same fitted `ColumnTransformer` from the
saved Joblib pipeline transforms the 78 input fields before SHAP evaluates the
classifier. Feature names are taken from the fitted preprocessor and mapped
back to the original CICIDS2017 feature names in their model order.

Generate one explanation from a real CICIDS2017 flow in PowerShell:

```powershell
python -c "from src.data_loader import load_csv; from src.explainability import explain_record; row = load_csv('data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv').iloc[[0]]; result = explain_record(row, top_features=10); print(result['predicted_class'], result['confidence']); [print(item) for item in result['top_features']]"
```

`ShapExplainer` can be reused for a small batch. Its default maximum is five
rows per call and ten displayed features per explanation; both limits are
configurable. It returns sorted contributions and positive/negative data ready
for future charts. A positive SHAP contribution moves the model output for the
predicted class upward; a negative contribution moves it downward. For this
Random Forest, TreeExplainer's per-class output is additive to the predicted
class probability, and the result includes the baseline, additive value, and
their difference from the classifier probability.

SHAP explains the behavior of this fitted model, not causal effects in networks.
It does not confirm an incident or establish that a feature caused malicious
activity. Correlated traffic features can share or redistribute attribution;
the background/feature-dependence assumptions and the CICIDS2017 data
limitations affect interpretation. Model confidence remains uncalibrated.

Install the declared dependency (already listed in `requirements.txt`) if it
is missing from the active Python environment:

```powershell
python -m pip install "shap>=0.46,<1"
```

## Phase 6 SQLite alert and prediction history

SentinelAI uses Python's built-in `sqlite3` module. The default database path is
`<project-root>\data\sentinelai.db`. It can be changed with
`SENTINELAI_DB_PATH` in the process environment or in a project-root `.env`
file (loaded by the application). Relative override paths are resolved from
the project root, never the current shell directory; an unset or blank
override uses the default. The parent directory is created when necessary.
The database and its indexes are created automatically when a database
operation runs, or can be initialized explicitly:

```powershell
python -c "from src.database import initialize_database; initialize_database(); print('SentinelAI database initialized')"
```

The `alerts` table stores a unique ID, UTC timestamp, predicted class,
`benign`/`malicious` status, model confidence, heuristic severity, optional
source filename, optional JSON record metadata, and optional explanation
summary. Indexes support timestamp, severity, class, and status queries.
Metadata is limited to the input fields supplied to the prediction result;
avoid storing sensitive or identifying traffic data unless necessary. Confidence
is an uncalibrated model probability, severity is a heuristic triage aid, and
rows represent model predictions—not confirmed incidents.

Saving is explicit; predictions are not automatically written to SQLite:

```powershell
python -c "from src.data_loader import load_csv; from src.prediction import predict_record; from src.database import save_prediction; path = 'data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv'; prediction = predict_record(load_csv(path).iloc[[0]]); print(save_prediction(prediction, source_file=path))"
```

To persist a Phase 4 batch result, `save_batch_prediction_result(result,
source_file=...)` saves successful predictions and skips rows marked as failed.
Batch writes are transactional: malformed successful prediction data or a
database error rolls back the entire insertion. SHAP summaries are stored only
when explicitly passed as `explanation_summary`; prediction does not generate
or persist explanations automatically.

Retrieve with pagination and optional filters:

```powershell
python -c "from src.database import get_alerts, get_alert, count_alerts; print(get_alerts(limit=20, severity='HIGH', status='malicious')); print(count_alerts())"
```

`get_alerts` supports `limit`, `offset`, `severity`, `predicted_class`,
`status`, `start_date`, and `end_date`. `get_alert(id)` returns one row,
`delete_alert(id)` deletes only that ID, and `count_alerts()` groups stored
predictions by severity and status. Values use parameterized SQL.

Run database tests in isolated temporary databases:

```powershell
python -m pytest tests/test_database.py -v
```

## Known model evaluation limitations

The current performance figures use a random stratified holdout from
CICIDS2017; they do not establish generalization to unseen capture days,
sessions, or real-world networks. Related traffic flows may occur across random
splits even after exact duplicate rows are removed. Rare attack categories have
limited test support. Classifier confidence is not calibrated as a real-world
probability of attack, and the severity rules are heuristic triage aids, not
validated security risk measurements.

## Class imbalance and evaluation

CICIDS2017 contains highly imbalanced classes. Class weights help penalize
errors on smaller classes, and macro F1 gives each represented class equal
weight during model selection. Weighted F1 and accuracy are also reported but
do not replace macro/per-class evaluation. When a class has no examples in a
holdout split, its support is reported as zero; it is not treated as an
independently evaluated class. Metrics are model results on the selected data
split, not guarantees of real-world attack detection.

## Run tests

```powershell
python -m pytest -v
```

Unit tests use small in-memory or temporary frames to test data-handling
behavior. They are not real intrusion records and are never used by the
training workflow.

## Phase 7 Streamlit dashboard

Install the project dependencies and launch the dashboard from the repository
root in Windows PowerShell:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The dashboard uses an almost-black navy theme with cyan, electric-blue, and
violet accents, shared metric cards, status indicators, page headers, and
Plotly styling. Navigation includes Security Overview, Live Traffic Monitor,
Threat Intelligence, Prediction Results, Explainable AI Lab, Alert Management,
Model Performance, and Settings & About. Overview and Threat Intelligence
summaries use actual saved SQLite predictions and show explanatory empty
states when there is no history.

**Live Traffic Monitor** analyzes uploaded CSVs in configurable batches; it
does not capture live packets or monitor a network interface. Upload a CSV
containing all 78 model features. The
dashboard previews the file, checks its headers, retains extra columns such as
`Label` in the output, and sends only the saved model's ordered feature columns
to the existing prediction pipeline in configurable batches. Complete results
are appended to an app-owned temporary CSV on the server; session state keeps
its path and aggregate counts rather than the full DataFrame. Prediction
Results displays at most 100 records per page, with metrics and charts computed
from all processed batches. It preserves the input rows and adds predicted
class, status, confidence, heuristic severity, and any row error. A compressed
ZIP containing the complete CSV can be downloaded when the compressed payload
is at most 50 MB. Larger archives remain on the server for the session and the
dashboard reports the size limit instead of sending a large WebSocket message.
Temporary files are removed when replaced or explicitly cleared, and stale
dashboard result files are pruned after 24 hours when a new prediction run starts.
Traffic metrics and category/severity charts are aggregated from the current
upload session without placing the complete prediction DataFrame in session state.

To explain an individual successful row, open **Explainable AI Lab**, enter its
record number, and choose **Generate SHAP explanation**. The display uses the
existing fitted Random Forest and SHAP module. Positive contributions push
the model output toward the predicted class; negative contributions push it
away. They do not prove causation or confirm a security incident.

**Threat Intelligence** presents summaries of saved SentinelAI predictions
only; no external threat-intelligence feed or IOC service is connected.
**Model Performance** reads the existing `artifacts\training_results.json`
without retraining. It displays the recorded validation comparison for Random
Forest and Logistic Regression and the selected Random Forest's holdout
metrics. Logistic Regression is shown as a validation benchmark only; there
is no Logistic Regression inference artifact in the models directory.

Predictions are not saved automatically. On **Prediction Results**, select the
**Number of predictions to save** (default 100, capped at the available
successful predictions), review the selected/available counts, check the
confirmation box, and choose **Save Predictions to Alert History**. The first
N successful rows in the server-side result CSV are streamed to SQLite; the
entire CSV is not loaded into memory. Failed prediction rows are never stored
and are reported as skipped. A result set can be saved only once per active
dashboard session to reduce accidental duplicates; rerunning predictions or
restarting the dashboard resets that session guard, so saving the same result
again in a later session can create duplicate alerts. Generated SHAP summaries
are included only for rows that were actually explained. **Alert Management**
provides severity/status/class/date filters, pagination, details, and confirmed
deletion. The default database is
`data\sentinelai.db`; override it for a local run with:

```powershell
$env:SENTINELAI_DB_PATH = "data\sentinelai-local.db"
python -m streamlit run app.py
```

To test the dashboard and its isolated database workflows:

```powershell
python -m pytest tests/test_dashboard.py -v
python -m pytest -v
```

### Screenshots

_Screenshots will be added after a locally captured dashboard review._

The dashboard does not capture packets, block traffic, or perform automated
security response. CICIDS2017 test metrics retain the limitations described
above: random stratified splits may share related flows across sets, rare
classes have limited support, confidence is uncalibrated, and severity is
heuristic triage rather than validated risk measurement.
