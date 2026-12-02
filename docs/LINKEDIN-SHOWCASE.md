# LinkedIn Showcase Draft — SC08 Machine Predictive Maintenance & Fault Priority System

> **Note:** Do not claim clickable mentions or publish until personally posted and verified on LinkedIn. Once published, record the live post URL in `docs/STEP-8.md`.

---

Excited to share our B.Tech Soft Computing Capstone Project at **Galgotias University**: **SC08 — Machine Predictive Maintenance & Fault Priority System**!

### The Problem
Unplanned industrial machine failures cause costly downtime and safety risks, while naive binary alerts often overwhelm maintenance teams with false alarms or miss critical failures.

### Our Hybrid Soft Computing Solution
We built an end-to-end **NumPy Artificial Neural Network (ANN) + Mamdani Fuzzy Inference System** deployed in **Streamlit**:
1. **NumPy ANN:** Predicts machine failure probability from real-time operating parameters (Product Type, Air & Process Temperature, Rotational Speed, Torque, Tool Wear).
2. **Mamdani Fuzzy Logic (11 Rules):** Combines ANN failure probability with physical Tool Wear (`0–260` min) and Torque (`0–80` Nm) to compute a `0–100` Severity Index and actionable priority (`LOW`, `MEDIUM`, `HIGH`, `URGENT`).

### Key Test Results & Trade-Offs
- **37 / 37** automated unit & contract tests passing (`python -m unittest discover -s tests -v`).
- **ANN Recall:** `0.9118` vs. Logistic Regression Baseline `0.8676` (+4.42% more failures caught).
- **Recall vs. False-Positive Trade-Off:** The ANN produces `231` false positives compared to `22` for the baseline—an intentional safety-first choice where the Mamdani fuzzy layer helps operators triage severity rather than blindly halting production.

### Team & Mentorship
- **Shivam Mishra** — Pipeline integration, Streamlit UI, and final verification
- **Anuj** — Data preprocessing & normalization
- **Ayush Kumar** — Custom NumPy ANN & baseline evaluation
- **Siddharth Anand** — Mamdani fuzzy inference & rule explainability
- **Faculty Guide:** Bipul Shahi, Galgotias University

### Repository & Screenshot
- **GitHub (Step 8 Branch):** https://github.com/mishra009shivam/Machine-Predictive-Maintenance-system/tree/step-8-final-demo
- **Attach Screenshot:** `docs/evidence/step6/UI-03-urgent-prediction.png`

#PredictiveMaintenance #SoftComputing #MachineLearning #FuzzyLogic #ArtificialNeuralNetworks #Streamlit #GalgotiasUniversity #BTechCapstone

