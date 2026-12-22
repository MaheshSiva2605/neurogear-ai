<div align="center">

# NEUROGEAR AI
### Intelligent Predictive Maintenance & Cost-Optimal Repair Prioritisation Platform

[![Live Demo](https://img.shields.io/badge/Live%20Platform-neurogear--ai.onrender.com-06b6d4?style=for-the-badge&logo=render&logoColor=white)](https://neurogear-ai.onrender.com)
[![ROC-AUC](https://img.shields.io/badge/MLP%20ROC--AUC-97.04%25-3b82f6?style=for-the-badge)](https://github.com/MaheshSiva2605/neurogear-ai)
[![Cost Saved](https://img.shields.io/badge/Cost%20Reduction-68.77%25-10b981?style=for-the-badge)](https://github.com/MaheshSiva2605/neurogear-ai)
[![Python](https://img.shields.io/badge/Python-NumPy%20%7C%20pandas%20%7C%20scikit--learn-8b5cf6?style=for-the-badge&logo=python&logoColor=white)](https://github.com/MaheshSiva2605/neurogear-ai)

**BAXI 2123 Computational Intelligence — Group NeuroGear**
*Faculty of Artificial Intelligence & Cyber Security (FAIX), Universiti Teknikal Malaysia Melaka (UTeM)*
*Supervised by **Ts. Dr. Khaled Cesar Al-Saih***

</div>

---

## Overview

Industrial CNC milling factories face costly trade-offs between **unplanned equipment breakdowns** (emergency repairs & halted production) and **over-frequent preventive servicing** (wasted labour and spare parts on healthy machines).

**NEUROGEAR AI** solves this with a unified **Hybrid Computational Intelligence** pipeline (`Predict → Decide → Optimise`) paired with an interactive full-stack analytics platform powered directly by Python:

```mermaid
flowchart LR
    A["7 Scaled CNC Sensors<br/>(Temp, RPM, Torque, Wear)"] --> B["1. MLP Neural Network<br/>(32 → 16 ReLU → Sigmoid)<br/>Outputs p_fail"]
    B --> C["2. Mamdani Fuzzy System<br/>(5 IF-THEN Rules + Centroid)<br/>Outputs Urgency 0–100"]
    C --> D["Factory Decision<br/>No Action / Inspect / Immediate"]
    E["3. 7-Gene Genetic Algorithm<br/>Tunes Fuzzy Membership Sets<br/>to Minimise RM Cost"] -.-> C
```

---

## Verified 5-Fold Stratified Cross-Validation Results

Evaluated honestly across **5-fold Stratified Cross-Validation** (`10,000` samples, `0` missing values, `3.39%` failure rate, zero data leakage — IDs and `TWF–RNF` sub-labels dropped, `StandardScaler` fit strictly inside each fold).

* **MLP Predictive Quality (5-Fold Mean ± Std):** `ROC-AUC = 0.9704 ± 0.0066`

| Model Version | Mean Total Cost ± Std (RM / 2,000 runs) | Cost Saved vs. Reactive | Missed Breakdowns |
|---|---:|---:|---:|
| Reactive Maintenance (Do Nothing) | RM 339,000.00 ± 2,000.00 | 0.00% | 67.8 ± 0.4 |
| Baseline: MLP Only (`p ≥ 0.5`) | RM 135,700.00 ± 12,480.38 | 59.97% | 21.4 ± 3.1 |
| Reduced 1: MLP + Fuzzy (No EA) | RM 115,940.00 ± 5,580.18 | 65.80% | 14.8 ± 1.5 |
| Reduced 2: MLP + GA (No Fuzzy) | RM 114,500.00 ± 5,924.53 | 66.22% | 13.2 ± 3.2 |
| **Full Hybrid: MLP + Fuzzy + GA** | **RM 105,860.00 ± 4,622.81** | **68.77%** | **10.6 ± 1.6** |

---

## Hybrid CI Architecture

### 1. Neural Network — Multi-Layer Perceptron (`scikit-learn`)
* **Inputs (7):** `Type` (`L=0, M=1, H=2`), `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`, and engineered `Temp_diff [K]` (`Process − Air`).
* **Structure:** 4 layers (`7 → 32 ReLU → 16 ReLU → 1 Sigmoid`), Adam optimiser, L2 regularisation (`alpha=0.01`), `max_iter=500`, log-loss convergence.

### 2. Mamdani Fuzzy Inference System (Pure `NumPy`)
* **Inputs:** `p_fail` (*Low, Medium, High*), `Tool wear` (*Low, High*), `Torque` (*Normal, High*).
* **5 Engineering IF–THEN Rules:**
  1. `IF failure risk is High THEN urgency is Critical`
  2. `IF failure risk is Medium AND (tool wear is High OR torque is High) THEN urgency is Critical`
  3. `IF failure risk is Medium AND tool wear is Low AND torque is Normal THEN urgency is Moderate`
  4. `IF failure risk is Low AND tool wear is High AND torque is High THEN urgency is Moderate`
  5. `IF failure risk is Low AND (tool wear is Low OR torque is Normal) THEN urgency is Low`
* **Defuzzification:** Mamdani min-max clipping + Centroid on `[0, 100]` mapped to **No Action (`< 35`)**, **Scheduled Inspection (`35–65`)**, or **Immediate Maintenance (`≥ 65`)**.

### 3. Genetic Algorithm Optimisation (Pure `NumPy`)
* **Chromosome (7 real-valued genes):** `[p1, p2, p3, w1, w2, t1, t2]` representing the fuzzy input membership boundaries.
* **Operators:** Population `40`, Generations `45`, Elitism `2`, Tournament Selection (`k=3`), Blend Crossover (`0.80`), Gaussian Mutation (`0.25`), trained strictly on inner 5-fold out-of-fold probabilities (`cross_val_predict`).

### Business Cost Matrix (Objective Function)

| Maintenance Action | Normal Machine (`y = 0`) | Failed Machine (`y = 1`) | Operational Meaning |
|---|---:|---:|---|
| **0: No Action** | RM 0 | RM 5,000 | Unplanned emergency breakdown & downtime |
| **1: Scheduled Inspection** | RM 150 | RM 1,200 | Early inspection catches wear, avoiding RM 5,000 disaster |
| **2: Immediate Maintenance** | RM 500 | RM 500 | Proactive overhaul prevents breakdown completely |

---

## Interactive Web Platform Modules

All charts, filters, predictions, fuzzy inference curves, and GA runs are powered live by `server.py` (using only Python's standard `http.server` + `NumPy`, `pandas`, and `scikit-learn`):

1. **Keynote Launch Showcase** — Interactive neural constellation, live CNC telemetry heartbeat, and clickable team cards jumping straight to each AI module.
2. **Overview Dashboard** — Real-time KPIs, Tool Wear Failure Risk Curve, Failure Mode Donut, Risk Distribution, and Immediate/Inspection Priority Switcher.
3. **Machine Analytics** — Searchable, filterable, sortable explorer across all 10,000 UCI records with live slice RM cost calculations.
4. **Failure Prediction** — Real-time sensor simulator with animated probability gauge, physical stress indicators (`Temp Diff`, `Power W`, `Overstrain`), and clear separation between MLP output and Fuzzy+GA action.
5. **Fuzzy Intelligence** — Interactive GA vs. Hand-Crafted toggle, live input membership curves, shaded Mamdani Centroid defuzzification graph, and 5 rule activation bars.
6. **Model Performance** — 5-Fold metrics, real ROC Curve, MLP Learning Curve, Ablation Comparison, and Fold 5 Action Matrices.
7. **GA Optimisation** — Live 7-Gene Genetic Algorithm runner (`POST /api/run_ga`) with customisable Population, Generations, Crossover, and Mutation sliders.
8. **Dataset Management** — Schema & leakage audit, EDA summary, raw preview, and live **Batch CSV Upload & Scoring** (`POST /api/batch_predict`).

---

## Quick Start (Local in VS Code)

```bash
# 1. Clone the repository
git clone https://github.com/MaheshSiva2605/neurogear-ai.git
cd neurogear-ai

# 2. Install the 3 core scientific libraries (pre-installed in Anaconda)
pip install -r requirements.txt

# 3. Launch the platform (opens http://127.0.0.1:8050 automatically)
python server.py
```

*(First run trains & caches the 5-fold Hybrid CI model in ~45 seconds; every launch afterwards starts in **< 1 second**, even offline!)*

### Cloud Deployment (Render)
* **Build Command:** `pip install -r requirements.txt && python server.py --build-cache`
* **Start Command:** `python server.py`

---

## Team NeuroGear

| Member | Matric No. | Module | Main Responsibility |
|---|---|---|---|
| **Rubiggah A/P S Mageswaran** | `B152520072` | Dataset | Prepare the dataset and input features |
| **Samitha A/P Patchamuthu** | `B152520073` | Neural Network | Build and test the MLP model |
| **Mahesh A/L Paramasiva Thaver** | `B152520026` | Fuzzy Logic | Create the fuzzy sets, rules and maintenance actions |
| **Yuvanraaj A/L Subramaniam** | `B152520081` | Genetic Algorithm | Tune the fuzzy settings and help connect the full system |

---

## Dataset Reference
* Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C
