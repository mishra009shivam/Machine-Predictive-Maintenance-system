# Step 6 — Test and Validate the Application

> **Academic Milestone:** Step 6 — Test and Validate the Application
> **Course / Project Code:** SC08 — Soft Computing
> **Project Title:** Machine Predictive Maintenance & Fault Priority System
> **Current Branch:** `step-6-revision`
> **Dataset:** UCI AI4I 2020 Predictive Maintenance Dataset (UCI Repository ID: 601)

---

## 1. Project and Environment Information

- **Project Title:** SC08 — Machine Predictive Maintenance & Fault Priority System
- **Repository Remote:** `https://github.com/mishra009shivam/Machine-Predictive-Maintenance-system.git`
- **Current Branch:** `step-6-revision`
- **Python Version:** 3.14.7 (64-bit, Windows)
- **Active Dependencies ([`requirements.txt`](../requirements.txt)):**
  - `numpy>=1.24,<2.0`
  - `pandas>=2.0,<3.0`
  - `scikit-learn>=1.3,<2.0`
  - `matplotlib>=3.7,<4.0`
  - `streamlit>=1.35,<2.0`
  - `joblib>=1.3,<2.0`
- **Testing Framework:** Python standard library `unittest` (requires zero external package dependencies).

---

## 2. Test Execution Overview & Scope

The testing framework evaluates the pipeline, defensive validation, exception handling, and asset recovery using Python's built-in `unittest` runner.

### Automated Unit Test Command
```bash
python -m unittest discover -s tests -v
```

### Verified Terminal Execution Output
```
test_t07_missing_ann_model_file (test_model_availability.TestModelAvailability.test_t07_missing_ann_model_file)
T07: Verify FileNotFoundError when ANN weights file is nonexistent. ... ok
test_t07_missing_normalization_file (test_model_availability.TestModelAvailability.test_t07_missing_normalization_file)
T07 Subtest: Verify FileNotFoundError when norm_params.json is nonexistent. ... ok
test_t08_recovery_after_missing_model_test (test_model_availability.TestModelAvailability.test_t08_recovery_after_missing_model_test)
T08: Verify system recovery when pipeline is initialized with real model assets. ... ok
test_t01_normal_prediction (test_prediction_pipeline.TestPredictionPipeline.test_t01_normal_prediction)
T01: Verify prediction under nominal machine operating conditions. ... ok
test_t02_lower_boundary_inputs (test_prediction_pipeline.TestPredictionPipeline.test_t02_lower_boundary_inputs)
T02: Verify system stability at absolute physical lower boundary limits. ... ok
test_t03_upper_boundary_inputs (test_prediction_pipeline.TestPredictionPipeline.test_t03_upper_boundary_inputs)
T03: Verify system behavior at supported upper boundary limits. ... ok
test_t04_out_of_range_inputs (test_prediction_pipeline.TestPredictionPipeline.test_t04_out_of_range_inputs)
T04: Verify defensive ValueError exception when inputs exceed physical bounds. ... ok
test_t05_invalid_text_in_numeric_fields (test_prediction_pipeline.TestPredictionPipeline.test_t05_invalid_text_in_numeric_fields)
T05: Verify defensive TypeError when non-numeric types are supplied. ... ok
test_t06_missing_or_none_inputs (test_prediction_pipeline.TestPredictionPipeline.test_t06_missing_or_none_inputs)
T06: Verify handling when required inputs are None or empty strings. ... ok
test_t09_independent_reference_comparison (test_prediction_pipeline.TestPredictionPipeline.test_t09_independent_reference_comparison)
T09: Verify pipeline output against an independently saved reference fixture. ... ok
test_apptest_limitation_documented (test_step6_reference_and_ui.TestT11StreamlitUIVerification.test_apptest_limitation_documented)
... ok
test_ui_evidence_files_exist (test_step6_reference_and_ui.TestT11StreamlitUIVerification.test_ui_evidence_files_exist)
... ok
test_torque_above_bound_raises (test_step6_reference_and_ui.TestT09bBoundaryEnforcement.test_torque_above_bound_raises)
... ok
test_torque_at_upper_bound_passes (test_step6_reference_and_ui.TestT09bBoundaryEnforcement.test_torque_at_upper_bound_passes)
... ok
test_wear_above_bound_raises (test_step6_reference_and_ui.TestT09bBoundaryEnforcement.test_wear_above_bound_raises)
... ok
test_wear_at_upper_bound_passes (test_step6_reference_and_ui.TestT09bBoundaryEnforcement.test_wear_at_upper_bound_passes)
... ok
test_old_gap_torque_150_raises (test_step6_reference_and_ui.TestT09bBoundaryEnforcement.test_old_gap_torque_150_raises)
... ok
test_old_gap_wear_300_raises (test_step6_reference_and_ui.TestT09bBoundaryEnforcement.test_old_gap_wear_300_raises)
... ok
test_both_out_of_range_raises (test_step6_reference_and_ui.TestT09bBoundaryEnforcement.test_both_out_of_range_raises)
... ok
test_torque_nan_raises (test_step6_reference_and_ui.TestT10NaNInf.test_torque_nan_raises)
... ok
test_torque_inf_raises (test_step6_reference_and_ui.TestT10NaNInf.test_torque_inf_raises)
... ok
test_torque_neg_inf_raises (test_step6_reference_and_ui.TestT10NaNInf.test_torque_neg_inf_raises)
... ok
test_wear_nan_raises (test_step6_reference_and_ui.TestT10NaNInf.test_wear_nan_raises)
... ok
test_wear_inf_raises (test_step6_reference_and_ui.TestT10NaNInf.test_wear_inf_raises)
... ok
----------------------------------------------------------------------
Ran 37 tests in 0.101s

OK
```

*Summary:* **37 tests run, 0 failures, 0 errors, status OK.** *(See [`docs/evidence/step6/unittest-output.txt`](evidence/step6/unittest-output.txt) for the full 37-test log, including `tests/test_step6_comprehensive.py` and `tests/reference_fuzzy_oracle.py`.)*

*Evidence Log File:* [`docs/evidence/step6/unittest-output.txt`](evidence/step6/unittest-output.txt)

> **Scope Clarification on UI vs. Pipeline Testing:**
> The automated test suite strictly evaluates the Python computational modules (`src/prediction.py`, `src/ann.py`, `src/fuzzy.py`, and model asset loaders). Interactive Streamlit browser rendering (HTML/CSS layout, button clicks, widget state resets) constitutes a separate UI verification layer and is not claimed as passed by the `unittest` execution.

---

## 3. Step 6 Test Matrix

### 3.1 Input-Range and Fuzzy-Universe Alignment (Faculty Revision)

**Faculty feedback:** *"Accepted input ranges and fuzzy rules still differ."*

#### 3.1.1 Root Cause

The fuzzy engine in [`src/fuzzy.py`](../src/fuzzy.py) defines its membership-function universes as:

| Input | Fuzzy Universe |
|---|---|
| `torque_Nm` | \[0, 80\] Nm |
| `tool_wear_min` | \[0, 260\] min |

Before this revision, [`src/prediction.py`](../src/prediction.py) `BOUNDS` permitted:

| Input | Old BOUNDS | Fuzzy Universe | Gap |
|---|---|---|---|
| `torque_Nm` | \[0, 150\] Nm | \[0, 80\] Nm | 80.1 – 150 Nm |
| `tool_wear_min` | \[0, 300\] min | \[0, 260\] min | 260.1 – 300 min |

Inputs in the gap were accepted by the pipeline but produced zero membership across all fuzzy rules. The fuzzy engine silently returned a fallback severity of 50.0 → priority MEDIUM, regardless of the ANN's output. For example:

- `torque_Nm=100 Nm, tool_wear_min=20 min` → ANN probability 1.0, but fuzzy priority **MEDIUM** (incorrect — no rules fired)
- `torque_Nm=40 Nm, tool_wear_min=280 min` → ANN probability 0.71, but fuzzy priority **MEDIUM** (zero rules fired)
- `torque_Nm=150 Nm, tool_wear_min=300 min` → ANN probability 1.0, but fuzzy priority **MEDIUM** (zero rules fired)

This silent downgrade of a 100% failure probability to MEDIUM is a safety-critical defect.

#### 3.1.2 Correction Applied

`BOUNDS` in [`src/prediction.py`](../src/prediction.py) has been tightened to match the fuzzy universe:

```python
BOUNDS = {
    "air_temp_K":           (250.0, 350.0),
    "process_temp_K":       (250.0, 350.0),
    "rotational_speed_rpm": (0.0,   5000.0),
    "torque_Nm":            (0.0,    80.0),   # aligned with fuzzy universe [0, 80]
    "tool_wear_min":        (0.0,   260.0),   # aligned with fuzzy universe [0, 260]
}
```

Callers passing values in the former gap now receive a clear `ValueError` before the fuzzy step, instead of a silent fallback:

```
ValueError: torque_Nm=80.1 is out of valid range [0.0, 80.0].
```

The Streamlit application (`app.py`) already enforced these caps at the UI layer. The pipeline now enforces them at the API layer for all callers.

---

### 3.2 Automated Pipeline Unit Test Matrix (T01 – T11)

| Test ID | Test Name | Objective | Inputs | Expected Result | Actual Result | Evidence Path |
| :---: | :--- | :--- | :--- | :--- | :---: | :---: |
| **T01** | **Normal Prediction** | Verify pipeline prediction under nominal operational conditions. | Type: `L`<br>$T_{\text{air}} = 300.0\,\text{K}, T_{\text{proc}} = 310.0\,\text{K}$<br>$\omega = 1500.0\,\text{rpm}, \tau = 40.0\,\text{Nm}, t_{\text{wear}} = 20.0\,\text{min}$ | Valid prediction dictionary returned; $P(\text{Failure}) \in [0, 1]$, Severity $\in [0, 100]$, Priority is `LOW` or `MEDIUM`, Rule R1 activated. | **PASS** | `docs/evidence/step6/unittest-output.txt` |
| **T02** | **Lower-Boundary Inputs** | Verify stability at physical lower limits without zero-division. | Type: `L`<br>$T_{\text{air}} = 250.0\,\text{K}, T_{\text{proc}} = 250.0\,\text{K}$<br>$\omega = 0.0\,\text{rpm}, \tau = 0.0\,\text{Nm}, t_{\text{wear}} = 0.0\,\text{min}$ | Valid prediction dictionary returned; probability and severity are non-NaN numbers within limits. Priority is valid. | **PASS** | `docs/evidence/step6/unittest-output.txt` |
| **T03** | **Upper-Boundary Inputs** | Verify behavior at the revised supported upper boundary ($\le 80\,\text{Nm}$, $\le 260\,\text{min}$). | Exact-boundary subtest: Type `H`, $\tau = 80.0\,\text{Nm}, t_{\text{wear}} = 260.0\,\text{min}$.<br>Above-boundary subtests: $\tau = 80.1\,\text{Nm}$ and $t_{\text{wear}} = 260.1\,\text{min}$. | Exact-boundary inputs succeed; at least one rule fires. Above-boundary inputs raise `ValueError` immediately (no silent fallback). | **PASS** | `docs/evidence/step6/unittest-output.txt` |
| **T04** | **Out-of-Range Inputs** | Verify defensive `ValueError` when inputs exceed physical bounds. | 1. $T_{\text{air}} < 250\,\text{K}$ or $> 350\,\text{K}$<br>2. $\omega < 0\,\text{rpm}$ or $> 5000\,\text{rpm}$<br>3. $\tau < 0\,\text{Nm}$ or $> 80.0\,\text{Nm}$<br>4. $t_{\text{wear}} < 0\,\text{min}$ or $> 260.0\,\text{min}$<br>5. Product type = `"X"` | Pipeline raises explicit `ValueError` identifying invalid field and revised boundary. | **PASS** | `docs/evidence/step6/unittest-output.txt` |
| **T05** | **Invalid Text in Numeric Fields** | Verify defensive `TypeError` when non-numeric types are supplied. | $T_{\text{air}} = \text{"300K"}$, $\tau = \text{"40Nm"}$, $\tau = \text{True}$, $t_{\text{wear}} = \text{"worn"}$ | Pipeline raises explicit `TypeError` stating input must be numeric (`int` or `float`). | **PASS** | `docs/evidence/step6/unittest-output.txt` |
| **T06** | **Missing or None Inputs** | Verify defensive handling for `None`, empty string, and `NaN`/`Inf`. | 1. `product_type = None` or `""`<br>2. `air_temp_K = None` or `""`<br>3. `air_temp_K = float("nan")` or `float("inf")` | Pipeline raises `TypeError` for `None`/empty numeric, and `ValueError` for empty type string or `nan`/`inf`. | **PASS** | `docs/evidence/step6/unittest-output.txt` |
| **T07** | **Missing ANN Model File** | Verify error handling when `results/ann_weights.npz` is unavailable. | Pass isolated nonexistent path: `weights_path="results/nonexistent_test.npz"` | Pipeline raises explicit `FileNotFoundError` with informative message. App displays error banner and halts. | **PASS** | `docs/evidence/step6/unittest-output.txt` |
| **T07 (Subtest)** | **Missing Normalization File** | Verify error handling when `norm_params.json` is unavailable. | Pass isolated nonexistent path: `norm_params_path="data/processed/nonexistent_test.json"` | Pipeline raises explicit `FileNotFoundError` with informative message. App displays error banner and halts. | **PASS** | `docs/evidence/step6/unittest-output.txt` |
| **T08** | **Restore Model and Recovery** | Verify system recovery when pipeline is re-instantiated with valid assets. | Standard initialization with real weights and normalization assets. | Pipeline initializes cleanly; prediction executes normally with valid return dictionary. | **PASS** | `docs/evidence/step6/unittest-output.txt` |
| **T09** | **Independent Reference Comparison** | Verify pipeline output against independently saved ground-truth values (not regenerated during test). | Normal case: Type `L`, $\tau = 40.0\,\text{Nm}$, $t_{\text{wear}} = 20.0\,\text{min}$.<br>Urgent case: Type `M`, $\tau = 80.0\,\text{Nm}$, $t_{\text{wear}} = 260.0\,\text{min}$. | `fault_probability` matches fixture within $\pm 0.0001$; `severity_index` matches within $\pm 0.01$; `priority` matches exactly. Values sourced from UI screenshots UI-02 and UI-03. | **PASS** | `docs/evidence/step6/unittest-output.txt`<br>`data/fixtures/step6_reference_cases.json` |
| **T09b** | **Unsupported Input Boundary** | Verify that inputs just above the fuzzy universe are rejected with `ValueError`. | $\tau = 80.1\,\text{Nm}$; $t_{\text{wear}} = 260.1\,\text{min}$; old gap inputs $\tau = 150\,\text{Nm}$, $t_{\text{wear}} = 300\,\text{min}$; combined out-of-range. | All out-of-range inputs raise `ValueError`. Valid-boundary inputs ($\tau = 80.0$, $t_{\text{wear}} = 260.0$) succeed. | **PASS** | `docs/evidence/step6/unittest-output.txt` |
| **T10** | **NaN / Inf Rejection** | Verify that NaN and Inf values are rejected before reaching the ANN or fuzzy engine. | `torque_Nm = NaN`, `torque_Nm = Inf`, `torque_Nm = -Inf`, `tool_wear_min = NaN`, `tool_wear_min = Inf`. | Each raises `ValueError`. | **PASS** | `docs/evidence/step6/unittest-output.txt` |
| **T11** | **Streamlit UI Verification** | Document AppTest limitation; confirm evidence files exist. | Check `docs/evidence/step6/UI-02-normal-prediction.png` and `UI-03-urgent-prediction.png` are present. | Evidence files exist on disk. AppTest limitation formally recorded (see §4.2). | **PASS** | `docs/evidence/step6/unittest-output.txt` |

---

### Structure of Test Execution

1. **T07 Dual Subtests:** T07 contains two isolated missing-file checks within [`tests/test_model_availability.py`](../tests/test_model_availability.py). Both use non-existent dummy paths; production assets are never modified.

2. **T09 (Revised):** The former self-repeatability test (calling `predict()` twice and comparing the two calls) has been replaced by an independent reference comparison. Expected values are pre-loaded from [`data/fixtures/step6_reference_cases.json`](../data/fixtures/step6_reference_cases.json) — a fixture whose values were established from manual UI screenshots before the test was written.  The test does **not** generate expected values by calling the pipeline during the test.

3. **T09b, T10, T11, and Comprehensive Parity Suite:**
   - [`tests/test_step6_reference_and_ui.py`](../tests/test_step6_reference_and_ui.py): boundary enforcement (`80.0`/`260.0` pass, `80.1`/`260.1`/`150`/`300` raise `ValueError`), `NaN`/`Inf` rejection, and `AppTest` limitation + screenshot existence (`T11`).
   - [`tests/reference_fuzzy_oracle.py`](../tests/reference_fuzzy_oracle.py) & [`tests/test_step6_comprehensive.py`](../tests/test_step6_comprehensive.py): independent pure-Python Mamdani fuzzy oracle (`LOW`, `MEDIUM`, `HIGH`, `URGENT`, overlap, lower boundary), end-to-end ANN-to-fuzzy parity across 4 Step 4 CSV rows (`1`, `10`, `500`, `1091`), corrupted-file/invalid-JSON recovery, and 11-rule grid coverage (`R1`–`R11` all fire).

---

### 3.3 Manual Streamlit UI Verification Matrix

Interactive browser and UI rendering tests evaluate frontend presentation, form responsiveness, and user interaction components in Streamlit. Manual browser verification was performed against the official root entry point (`app.py`), and genuine application screenshot evidence has been archived in [`docs/evidence/step6/`](evidence/step6/).

| Test ID | Test Case | Actual Result | Test Status | Evidence Reference & Status |
| :---: | :--- | :--- | :---: | :--- |
| **UI-01** | **Input form visibility** | All six input fields and Run Prediction Pipeline button were visible | **PASS** | [`docs/evidence/step6/UI-01-input-form.png`](evidence/step6/UI-01-input-form.png)<br>*(Available — verified application capture)* |
| **UI-02** | **Normal prediction** | Probability 2.16%, raw probability 0.0216, fuzzy severity 15.53/100, priority LOW, MACHINE HEALTHY status | **PASS** | [`docs/evidence/step6/UI-02-normal-prediction.png`](evidence/step6/UI-02-normal-prediction.png)<br>*(Available — verified application capture)* |
| **UI-03** | **Urgent prediction** | Probability 99.99%, raw probability 0.9999, fuzzy severity 84.47/100, priority URGENT | **PASS** | [`docs/evidence/step6/UI-03-urgent-prediction.png`](evidence/step6/UI-03-urgent-prediction.png)<br>*(Available — verified application capture)* |
| **UI-04** | **Rule explainability** | Urgent maintenance recommendation was displayed correctly. The live Streamlit rule explanation container confirmed that fuzzy rules R9 and R10 fired. | **PASS** | [`docs/evidence/step6/UI-04-rule-explainability.png`](evidence/step6/UI-04-rule-explainability.png)<br>*(Available — verified recommendation capture)* |
| **UI-05** | **Dark mode** | Dark mode was manually verified; input labels, prediction results, priority status, rule explanation and maintenance recommendation were readable | **PASS** | [`docs/evidence/step6/UI-05-dark-mode.png`](evidence/step6/UI-05-dark-mode.png)<br>*(Available — verified application capture)* |

#### UI-04 Verified Maintenance Recommendation & Confirmed Fired Rules

- **Observed Maintenance Recommendation (Exact Output):**
  > "STOP MACHINE IMMEDIATELY. Conduct full mechanical inspection and replace worn components before resuming operation. Do not continue under current load conditions."

- **Confirmed Fired Fuzzy Rules:**
  The live Streamlit rule explanation container confirmed that fuzzy rules **R9** and **R10** fired:
  - **Rule R9:** $\text{FP} = \text{HIGH}$ and $\text{TW} = \text{HIGH}$. High ANN failure probability combined with high tool wear — physical degradation corroborates the ML anomaly flag.
  - **Rule R10:** $\text{FP} = \text{HIGH}$ and $\text{TQ} = \text{HIGH}$. High ANN failure probability combined with high torque — heavy mechanical loading amplifies failure risk.

#### Evidence Screenshot Inventory

All five genuine screenshot files have been saved to [`docs/evidence/step6/`](evidence/step6/):
- [`UI-01-input-form.png`](evidence/step6/UI-01-input-form.png) — Machine operating parameters sidebar with all six input controls and Run Prediction Pipeline button.
- [`UI-02-normal-prediction.png`](evidence/step6/UI-02-normal-prediction.png) — Normal prediction under nominal operational conditions, green healthy banner, 2.16% probability, LOW priority.
- [`UI-03-urgent-prediction.png`](evidence/step6/UI-03-urgent-prediction.png) — Critical failure regime, red failure banner, 99.99% probability, URGENT priority, 84.47 severity.
- [`UI-04-rule-explainability.png`](evidence/step6/UI-04-rule-explainability.png) — High-resolution crop of the Actionable Maintenance Recommendation banner.
- [`UI-05-dark-mode.png`](evidence/step6/UI-05-dark-mode.png) — Complete dashboard rendered in Streamlit dark mode verifying readability and color contrast.

---

### 3.4 Manual Streamlit Model Availability & Recovery Verification (T07 & T08)

| Test ID | Test Scenario | Execution Environment | Actual Result | Status | Evidence Type |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **T07** | **Missing Model File UI Handling** | Isolated temporary project copy (Port 8502) | Missing ANN weights caused a clear Streamlit error message, and the sidebar and prediction form were completely hidden. | **PASS** | Manually verified |
| **T08** | **Model Restoration & UI Recovery** | Isolated temporary project copy (Port 8502) | After restoring the original `results/` and `data/` folders and restarting Streamlit, the interface loaded successfully. Normal prediction returned 2.16% failure probability, 15.53 severity, LOW priority. | **PASS** | Manually verified |

---

## 4. Known Limitations & Technical Findings

### 4.1 Input-Range / Fuzzy-Universe Gap (Resolved in this revision)

Before this revision, `BOUNDS` in `src/prediction.py` permitted torque up to 150 Nm and tool wear up to 300 min, while the fuzzy engine only supports up to 80 Nm and 260 min. Inputs in the gap triggered a silent fallback severity of 50 → MEDIUM regardless of the ANN output — a safety-critical defect.

**Resolution:** `BOUNDS` has been tightened to match the fuzzy universe. Inputs in the former gap now raise `ValueError` with a clear message. Valid predictions within [0, 80] Nm and [0, 260] min are unchanged. The Streamlit UI already enforced these caps at the slider level; this revision extends enforcement to the API layer.

### 4.2 Streamlit AppTest Compatibility (Documented Limitation)

`streamlit.testing.v1.AppTest.from_file('app.py').run()` was attempted during this revision but could not complete reliably in this environment (the task ran without producing captured metric values and was cancelled).

**What this means:** Automated verification of the exact numeric values rendered in the browser (e.g., the "2.16%" text in the probability metric widget) could not be performed programmatically.

**Substitute evidence:**
1. **Pipeline-level reference test (T09):** The `predict()` function is called with the same inputs as the UI screenshots and the numeric outputs are compared against pre-saved fixture values (`data/fixtures/step6_reference_cases.json`). Since `app.py` calls `predict()` and displays its return values directly, matching at the pipeline level is equivalent to matching the displayed values.
2. **Manual screenshots:** UI-02 and UI-03 in `docs/evidence/step6/` show the exact rendered probability, severity, and priority for the normal and urgent reference cases.
3. **T11 test:** Formally records this limitation and verifies that the evidence files are present on disk.

### 4.3 Streamlit Number Input Clearing Behavior

Deleting all text in a number input does not pass `None` or empty string to the backend; Streamlit automatically restores the initialized `value` parameter upon losing focus. Direct pipeline tests (T06) independently verify that if `None` or `""` reaches the backend, `TypeError`/`ValueError` is properly raised.

### 4.4 Absence of Vibration Sensor

The AI4I 2020 dataset contains no accelerometer or vibration transducer. Mechanical resistance is monitored via `Torque [Nm]`.

---

## 5. Fixes and Retests

### 5.1 T03 — Upper-Boundary Behavior (Original issue)

The initial draft of `test_t03_upper_boundary_inputs` asserted `URGENT` priority on inputs of 150.0 Nm and 300.0 min. Because these values exceeded the fuzzy membership universe ceilings, no rules fired, triggering the safe fallback severity (50.0 → MEDIUM). The assertion was corrected to evaluate the true supported upper boundary (80.0 Nm and 260.0 min), which activates Rules R9 and R10 to yield 84.47 / URGENT.

### 5.2 T03 — Gap Subtest Replaced (this revision)

The T03 subtest that previously *documented* the silent fallback behavior for inputs of 150 Nm / 300 min has been replaced. After tightening `BOUNDS`, those inputs now raise `ValueError` and are tested in T09b (see §3.2). The former gap is no longer a valid operating regime.

### 5.3 T09 — Self-Repeatability Replaced with Reference Comparison (this revision)

The former T09 called `predict()` twice with the same inputs and asserted the two results were equal. While this verified determinism, it did not confirm correctness against an independent ground truth. The test has been replaced by a comparison against pre-saved values from `data/fixtures/step6_reference_cases.json`.

### 5.4 T04 — Comment Annotations Updated

T04 out-of-range boundary comments updated from "Above 150.0" / "Above 300.0" to reflect the revised `BOUNDS` of 80.0 Nm and 260.0 min.

---

## 6. Team Responsibilities — Step 6

| Team Member | Responsibility |
|---|---|
| Shivam Mishra | Automated testing, prediction pipeline validation and integration of test results |
| Anuj | Manual UI testing and verification of normal and urgent prediction scenarios |
| Ayush | Evidence screenshot organization and verification |
| Siddharth | Test report preparation, documentation review and test case validation |

---

## 7. Step 6 Milestone Status

- [x] **Automated Testing:** COMPLETE (all tests passing; verified in [`docs/evidence/step6/unittest-output.txt`](evidence/step6/unittest-output.txt)).
- [x] **Manual UI Testing:** COMPLETE (All five manual UI test cases UI-01 through UI-05 verified as PASS).
- [x] **Screenshot Evidence Archival:** COMPLETE (All 5 screenshots saved in [`docs/evidence/step6/`](evidence/step6/)).
- [x] **Rule Activation Verification:** COMPLETE (Fuzzy rules R9 and R10 confirmed in live UI rule container).
- [x] **Input-Range / Fuzzy-Universe Alignment:** COMPLETE (`BOUNDS` tightened to [0, 80] Nm and [0, 260] min; gap inputs now raise `ValueError`).
- [x] **Independent Reference Comparison (T09):** COMPLETE (fixture-based comparison against UI screenshot values).
- [x] **Unsupported-Input Tests (T09b, T10):** COMPLETE (boundary, gap, NaN, Inf).
- [x] **AppTest Limitation:** DOCUMENTED (§4.2; T11 passes with recorded limitation).
- [x] **Team Contribution Attribution:** COMPLETE (§6).
