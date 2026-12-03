# Step 8 Demonstration Notes

- **Branch:** `step-8-final-demo`
- **Tested Code Commit:** `e0cff7048497a71f0bd47b2f2130dfb5c9bb6385`
- **Environment:** Python 3.14.7 on Windows (`streamlit==1.64.0`, `numpy==2.5.2`, `pandas==3.0.5`, `scikit-learn==1.9.1`)

## 1. Demonstration Scenarios (Executed via `PredictiveMaintenancePipeline`)
See `demo-scenarios-output.txt` for exact JSON outputs:
1. **Normal (`L`, 300 K, 310 K, 1500 rpm, 40 Nm, 20 min):**
   - Failure Probability: `0.0216` (2.16%)
   - Severity Index: `15.53`
   - Priority: `LOW`
2. **Urgent (`M`, 304 K, 314 K, 1180 rpm, 80 Nm, 235 min):**
   - Failure Probability: `0.9998` (99.98%)
   - Severity Index: `84.47`
   - Priority: `URGENT`
3. **Boundary (`M`, 300 K, 310 K, 1500 rpm, 40 Nm, 260 min):**
   - Failure Probability: `0.8222` (82.22%)
   - Severity Index: `84.47`
   - Priority: `URGENT` (exact upper bound `260.0` min accepted)
4. **Invalid Input (`M`, 300 K, 310 K, 1500 rpm, 85 Nm, 20 min):**
   - `ValueError: Input 'torque_Nm' value 85.0 is out of valid physical range [0.0, 80.0].`

## 2. Baseline vs. ANN Comparison
- **ANN Recall:** `0.9118` (62 / 68 failures caught)
- **Fixed-Rule Baseline (Matzka 2020: `HDF OR PWF OR TWF OR OSF`) Recall:** `0.8676` (59 / 68 failures caught)
- **ANN False Positives:** `231`
- **Baseline False Positives:** `22`
- **Trade-off:** The ANN catches 3 additional failures (+4.42% recall) at the cost of 209 more false-positive alerts, which is an intentional safety-first trade-off mitigated by the Mamdani fuzzy severity layer.

## 3. Browser Automation / Screenshot Limitation
- Automated browser screenshot capture via `chrome_devtools` MCP was unavailable in this environment (`chrome_devtools` MCP server not exposed).
- Streamlit server (`python -m streamlit run app.py --server.headless true --server.port 8501`) started cleanly.
- Genuine manual UI screenshots from the identical Step 6 UI (`UI-01-input-form.png` through `UI-05-dark-mode.png`) are preserved in `docs/evidence/step6/`.

