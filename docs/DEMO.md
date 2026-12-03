# SC08 — Application Demo & UI Evidence

**Evidence Branch:** `step-7-final-audit`

## 1. Project Overview

The Machine Predictive Maintenance & Fault Priority System is a Streamlit-based application that combines a Pure NumPy Artificial Neural Network (ANN) and a Mamdani Fuzzy Inference System (FIS).

It predicts machine failure probability and assigns a maintenance priority: `LOW`, `MEDIUM`, `HIGH`, or `URGENT`.

## 2. Valid Input Bounds & Verified Test Evidence

- **Torque:** `0–80 Nm`
- **Tool Wear:** `0–260 min`
- **Verified Automated Tests:** `37` passing unit tests (`python -m unittest discover -s tests -v`).

## 3. Historical Step 6 UI Evidence (Screenshots)

The following screenshots are preserved as **historical Step 6 UI evidence** from `docs/evidence/step6/`:

### UI-01: Input Form
![Input Form](evidence/step6/UI-01-input-form.png)

### UI-02: Normal Prediction
![Normal Prediction](evidence/step6/UI-02-normal-prediction.png)

### UI-03: Urgent Prediction
![Urgent Prediction](evidence/step6/UI-03-urgent-prediction.png)

### UI-04: Rule Explainability
![Rule Explainability](evidence/step6/UI-04-rule-explainability.png)

### UI-05: Dark Mode
![Dark Mode](evidence/step6/UI-05-dark-mode.png)

## 4. Historical Step 6 Example Predictions

| Scenario | Failure Probability | Severity | Priority |
|---|---:|---:|---|
| Normal | 2.16% | 15.53 | LOW |
| Urgent | 99.82% | 84.47 | URGENT |

## 5. How to Run the Application

### Requirements
- Python 3.9 or higher
- Project dependencies installed

### Installation & Execution

Clone the repository and switch to the evidence branch:

```bash
git clone https://github.com/mishra009shivam/Machine-Predictive-Maintenance-system.git
cd Machine-Predictive-Maintenance-system
git checkout step-7-final-audit
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the unit test suite:

```bash
python -m unittest discover -s tests -v
```

Run the application:

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

## 6. Application Status

This is a locally executed Streamlit application. It is not currently deployed as a public hosted service.

## 7. Project Repository

[SC08 — Machine Predictive Maintenance & Fault Priority System](https://github.com/mishra009shivam/Machine-Predictive-Maintenance-system)
