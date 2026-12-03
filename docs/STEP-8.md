# SC08 — Step 8: Final Demonstration, Showcase, and Handover

## 1. Project Overview
- **Project:** SC08 — Machine Predictive Maintenance & Fault Priority System
- **Program:** B.Tech Soft Computing Capstone Project, Galgotias University
- **Faculty Guide:** Bipul Shahi
- **Architecture:** Hybrid NumPy Artificial Neural Network (ANN) for failure probability prediction + Mamdani Fuzzy Inference System (11 rules, centroid defuzzification) for maintenance severity scoring and priority classification (`LOW`, `MEDIUM`, `HIGH`, `URGENT`), served via a Streamlit web application (`app.py`).

## 2. Final Branch & Repository Information
- **Repository:** https://github.com/mishra009shivam/Machine-Predictive-Maintenance-system
- **Active Step 8 Branch:** `step-8-final-demo`
- **Base Branch:** `step-7-final-audit` (commit `e0cff7048497a71f0bd47b2f2130dfb5c9bb6385`)
- **Main Branch:** Untouched (`origin/main` at `ecd6f60`)

## 3. Tested Code Commit Hash
- **Tested Code Commit:** `e0cff7048497a71f0bd47b2f2130dfb5c9bb6385`
- **Documentation Commit:** Pending user approval (Step 8 documentation and evidence added on `step-8-final-demo` after testing `e0cff70`).

## 4. Python Version & Environment
- **OS:** Windows (`Microsoft Windows NT 10.0.26200.0`)
- **Python:** `Python 3.14.7`
- **Key Packages:** `streamlit==1.64.0`, `numpy==2.5.2`, `pandas==3.0.5`, `scikit-learn==1.9.1`
- **Full record:** [environment-info.txt](https://github.com/mishra009shivam/Machine-Predictive-Maintenance-system/blob/step-8-final-demo/docs/evidence/step8/environment-info.txt)

## 5. Test Command & Actual Test Results
- **Command:** `python -m unittest discover -s tests -v`
- **Result:** `Ran 37 tests in 0.101s` — **OK** (37 passed, 0 failed, 0 skipped)
- **Full output:** [unittest-output.txt](https://github.com/mishra009shivam/Machine-Predictive-Maintenance-system/blob/step-8-final-demo/docs/evidence/step8/unittest-output.txt)

## 6. Demonstration Scenarios & Actual Outcomes
Executed against `PredictiveMaintenancePipeline` (`src/prediction.py`) on commit `e0cff70`:

| Scenario | Inputs (`Type`, `Air K`, `Proc K`, `RPM`, `Torque Nm`, `Wear min`) | Failure Prob. | Severity Index | Priority |
| :--- | :--- | :---: | :---: | :---: |
| **1. Normal** | `L`, `300`, `310`, `1500`, `40`, `20` | `0.0216` (2.16%) | `15.53` | `LOW` |
| **2. Urgent** | `M`, `304`, `314`, `1180`, `80`, `235` | `0.9998` (99.98%) | `84.47` | `URGENT` |
| **3. Boundary** | `M`, `300`, `310`, `1500`, `40`, `260` | `0.8222` (82.22%) | `84.47` | `URGENT` |
| **4. Invalid Input** | `M`, `300`, `310`, `1500`, `85`, `20` | `ValueError: Input 'torque_Nm' value 85.0 is out of valid physical range [0.0, 80.0].` | — | — |

- **Full output:** [demo-scenarios-output.txt](https://github.com/mishra009shivam/Machine-Predictive-Maintenance-system/blob/step-8-final-demo/docs/evidence/step8/demo-scenarios-output.txt)

## 7. Screenshot & Video Evidence Paths
- **Step 8 Evidence Directory:** `docs/evidence/step8/`
  - `unittest-output.txt`
  - `environment-info.txt`
  - `demo-scenarios-output.txt`
  - `demo-notes.md`
- **UI Screenshots (Step 6):** `docs/evidence/step6/UI-01-input-form.png` through `UI-05-dark-mode.png`
- **Limitation:** Automated browser screenshot/video capture via `chrome_devtools` MCP was unavailable in this session; Streamlit server startup (`http://localhost:8501`) was verified and pipeline outputs were recorded directly.

## 8. ANN & Fuzzy Logic Explanation
- **ANN (`src/ann.py`):** Custom NumPy multi-layer perceptron trained on normalized AI4I 2020 sensor features (`Type`, `Air temperature`, `Process temperature`, `Rotational speed`, `Torque`, `Tool wear`) outputting calibrated failure probability in `[0, 1]`.
- **Fuzzy Logic (`src/fuzzy.py`):** Mamdani fuzzy inference engine taking ANN failure probability, `tool_wear_min` (`0–260` min), and `torque_Nm` (`0–80` Nm) across 11 rules with centroid defuzzification to produce a continuous `0–100` Severity Index and discrete priority (`LOW`, `MEDIUM`, `HIGH`, `URGENT`).

## 9. Baseline Comparison & False-Positive / False-Negative Trade-off
- **ANN Recall:** `0.9118` (62 / 68 failures detected) | **False Positives:** `231`
- **Fixed-Rule Baseline (Matzka 2020: `HDF OR PWF OR TWF OR OSF`) Recall:** `0.8676` (59 / 68 failures detected) | **False Positives:** `22`
- **Operational Trade-off:** In predictive maintenance, missed failures (false negatives) risk catastrophic machine damage and downtime. The ANN prioritizes higher recall (+4.42% over baseline), while the Mamdani fuzzy layer contextualizes alerts with physical torque and tool wear so operators can triage `LOW`/`MEDIUM` alerts without unnecessary emergency shutdowns.

## 10. Team Contributions & Demonstration Responsibilities

| Member | Core Contribution | Demo Responsibility | Technical Decision | Known Limitation | System Connection |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Shivam Mishra** | Pipeline integration (`src/prediction.py`), Streamlit UI (`app.py`), Git/Step 6–8 verification | Live UI & end-to-end demo | Strict input bounds (`0–80` Nm, `0–260` min) matching fuzzy universes | No automated browser UI test suite | Connects ANN + Fuzzy + UI into one deployable app |
| **Anuj** | Data preprocessing (`src/preprocessing.py`, `src/prepare_data.py`) | Dataset & normalization walkthrough | Z-score / min-max scaling saved in `norm_params.json` | Trained on static AI4I 2020 dataset | Supplies clean normalized features to ANN & baseline |
| **Ayush Kumar** | Custom NumPy ANN (`src/ann.py`) & baseline comparison (`src/baseline.py`) | Model metrics & recall vs. FP trade-off | Class-weighted / recall-oriented threshold | Higher false positives (`231`) vs. baseline (`22`) | Provides failure probability input to fuzzy layer |
| **Siddharth Anand** | Mamdani fuzzy inference (`src/fuzzy.py`) & rule explainability | Fuzzy rules & severity scoring | 11-rule Mamdani system with centroid defuzzification | Fixed triangular/trapezoidal membership functions | Translates raw probability + sensor wear/torque into actionable priority |

## 11. Known Limitations & Unresolved Issues
- Automated Streamlit UI browser testing (`chrome_devtools` MCP / `AppTest` visual capture) is not automated; UI verification relies on manual screenshots (`docs/evidence/step6/`).
- Model is trained offline on the AI4I 2020 dataset without live PLC/IoT streaming ingestion.
- Higher false-positive count (`231`) compared to the Matzka (2020) fixed-rule baseline (`22`) is an intentional recall-first trade-off.

## 12. LinkedIn Showcase URL
- **Status:** Published (2 December 2026)
- **Published URL:** https://lnkd.in/p/gW7J9hPa
- **Post Contents:** Includes the project description, technical implementation (hybrid NumPy ANN + Mamdani Fuzzy Inference System), actual evaluation results (37/37 tests passing, ANN recall 0.9118 vs. baseline 0.8676, 231 vs. 22 false positives), team credits, faculty guide (Bipul Shahi), Galgotias University, and the public GitHub branch link (`step-8-final-demo`).

## 13. Final Handover Checklist
- [x] `step-8-final-demo` branch created from verified `step-7-final-audit` (`e0cff70`)
- [x] Full unit test suite executed (`37` passed, `0` failed, `0` skipped)
- [x] All 4 demonstration scenarios verified and recorded
- [x] Step 8 evidence organized in `docs/evidence/step8/`
- [x] `docs/STEP-8.md` and `docs/LINKEDIN-SHOWCASE.md` created
- [x] Set B deliverables in `docs/submission/` preserved unchanged
- [ ] User review, commit, and push of `step-8-final-demo`
- [x] LinkedIn showcase post published and URL recorded

## 14. Portal Submission Status
- **Authoritative Submission (Set B):** `docs/submission/` (`SC08REPORTFINAL.pdf`, `SC08_REPORT_FINAL.docx`, `SC08PRESENTATIONFINAL (1).pdf`, `SC08_PRESENTATION_FINAL.pptx`) — uploaded to faculty portal.
- **Faculty Approval:** Pending faculty evaluation.

