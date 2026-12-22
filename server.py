"""
NEUROGEAR AI — Intelligent Predictive Maintenance Platform (Backend Server)
BAXI 2123 Computational Intelligence — Group NeuroGear (UTeM FAIX)

Runs directly in VS Code using ONLY Python built-ins + NumPy, pandas, scikit-learn.
Zero Node.js or extra pip installs required!

Usage in VS Code Terminal:
    & "C:\\Users\\Acer\\anaconda3\\python.exe" "neurogear_dashboard\\server.py"
Opens http://127.0.0.1:8050 automatically in your browser.
"""

import json
import os
import pickle
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ==============================================================================
# Configuration & Paths
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
LOCAL_CSV = BASE_DIR / "ai4i2020.csv"
CACHE_FILE = BASE_DIR / "neurogear_model_cache_v2.pkl"
HTML_FILE = BASE_DIR / "index.html"

SEED = 42
IS_CLOUD = "PORT" in os.environ
HOST = "0.0.0.0" if IS_CLOUD else "127.0.0.1"
PORT = int(os.environ.get("PORT", 8050))

FIXED_C1, FIXED_C2 = 35.0, 65.0
HAND_7 = [0.25, 0.50, 0.75, 120.0, 200.0, 45.0, 60.0]
MUT_SCALES_7 = np.array([0.03, 0.05, 0.07, 15.0, 15.0, 3.5, 3.5])

ACTION_LABELS = {
    0: "No Action",
    1: "Scheduled Inspection",
    2: "Immediate Maintenance",
}


# ==============================================================================
# 1. Business Cost Model & MLP Builder (Matches Notebook Exactly)
# ==============================================================================
def compute_maintenance_cost(y_true, actions):
    y_true = np.asarray(y_true)
    actions = np.asarray(actions)
    cost = np.zeros(len(y_true), dtype=float)
    cost[(actions == 0) & (y_true == 0)] = 0.0
    cost[(actions == 0) & (y_true == 1)] = 5000.0
    cost[(actions == 1) & (y_true == 0)] = 150.0
    cost[(actions == 1) & (y_true == 1)] = 1200.0
    cost[actions == 2] = 500.0
    return float(cost.sum())


def make_mlp(seed):
    return MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        alpha=0.01,
        max_iter=500,
        early_stopping=False,
        random_state=seed,
    )


# ==============================================================================
# 2. Mamdani Fuzzy Inference System (Pure NumPy)
# ==============================================================================
def trimf(x, a, b, c):
    x = np.asarray(x, dtype=float)
    left = np.where(b > a, (x - a) / (b - a + 1e-12), 1.0)
    right = np.where(c > b, (c - x) / (c - b + 1e-12), 1.0)
    return np.clip(np.minimum(left, right), 0.0, 1.0)


def trapmf(x, a, b, c, d):
    x = np.asarray(x, dtype=float)
    left = np.where(b > a, (x - a) / (b - a + 1e-12), np.where(x >= b, 1.0, 0.0))
    right = np.where(d > c, (d - x) / (d - c + 1e-12), np.where(x <= c, 1.0, 0.0))
    return np.clip(np.minimum(left, right), 0.0, 1.0)


U_GRID = np.linspace(0, 100, 51)
OUT_LOW = trapmf(U_GRID, 0, 0, 20, 40)
OUT_MOD = trimf(U_GRID, 25, 50, 75)
OUT_CRIT = trapmf(U_GRID, 60, 80, 100, 100)


def fuzzy_predict_detailed(p_fail, tool_wear, torque, params7):
    p1, p2, p3, w1, w2, t1, t2 = params7

    p_low = trapmf(p_fail, 0.0, 0.0, p1, p2)
    p_med = trimf(p_fail, p1, p2, p3)
    p_high = trapmf(p_fail, p2, p3, 1.0, 1.0)

    w_low = trapmf(tool_wear, 0.0, 0.0, w1, w2)
    w_high = trapmf(tool_wear, w1, w2, 300.0, 300.0)

    t_norm = trapmf(torque, 0.0, 0.0, t1, t2)
    t_high = trapmf(torque, t1, t2, 100.0, 100.0)

    r1_crit = p_high
    r2_crit = np.minimum(p_med, np.maximum(w_high, t_high))
    r3_mod = np.minimum(p_med, np.minimum(w_low, t_norm))
    r4_mod = np.minimum(p_low, np.minimum(w_high, t_high))
    r5_low = np.minimum(p_low, np.maximum(w_low, t_norm))

    alpha_low = r5_low
    alpha_mod = np.maximum(r3_mod, r4_mod)
    alpha_crit = np.maximum(r1_crit, r2_crit)

    agg = np.maximum.reduce([
        np.minimum(alpha_low[:, None], OUT_LOW[None, :]),
        np.minimum(alpha_mod[:, None], OUT_MOD[None, :]),
        np.minimum(alpha_crit[:, None], OUT_CRIT[None, :]),
    ])

    denom = agg.sum(axis=1)
    urgency = np.where(denom > 1e-12, (agg * U_GRID[None, :]).sum(axis=1) / (denom + 1e-12), 0.0)

    actions = np.zeros(len(urgency), dtype=int)
    actions[(urgency >= FIXED_C1) & (urgency < FIXED_C2)] = 1
    actions[urgency >= FIXED_C2] = 2

    details = {
        "rules": {
            "r1": r1_crit,
            "r2": r2_crit,
            "r3": r3_mod,
            "r4": r4_mod,
            "r5": r5_low,
        },
        "memberships": {
            "p_low": p_low,
            "p_med": p_med,
            "p_high": p_high,
            "w_low": w_low,
            "w_high": w_high,
            "t_norm": t_norm,
            "t_high": t_high,
        },
        "agg": agg,
    }
    return urgency, actions, details


def fuzzy_predict_actions(p_fail, tool_wear, torque, params7):
    urgency, actions, _ = fuzzy_predict_detailed(p_fail, tool_wear, torque, params7)
    return urgency, actions


# ==============================================================================
# 3. Genetic Algorithm (7-Gene Fuzzy MF & 1-Gene No-Fuzzy)
# ==============================================================================
def repair_7(g):
    g = np.array(g, dtype=float)
    g[0] = np.clip(g[0], 0.01, 0.30)
    g[1] = np.clip(g[1], g[0] + 0.05, 0.65)
    g[2] = np.clip(g[2], g[1] + 0.05, 0.95)
    g[3] = np.clip(g[3], 90.0, 210.0)
    g[4] = np.clip(g[4], g[3] + 15.0, 255.0)
    g[5] = np.clip(g[5], 38.0, 60.0)
    g[6] = np.clip(g[6], g[5] + 5.0, 75.0)
    return g


def random_7(rng):
    return repair_7([
        rng.uniform(0.01, 0.25), rng.uniform(0.10, 0.55), rng.uniform(0.30, 0.90),
        rng.uniform(100.0, 200.0), rng.uniform(160.0, 250.0),
        rng.uniform(40.0, 58.0), rng.uniform(50.0, 72.0),
    ])


def run_ga_fuzzy_7(p_train, wear_train, torque_train, y_train,
                   pop_size=40, n_gen=45, cx_rate=0.8, mut_rate=0.25, seed=42):
    rng = np.random.default_rng(seed)
    pop = np.array([repair_7(HAND_7)] + [random_7(rng) for _ in range(pop_size - 1)])

    def fitness(chrom):
        _, acts = fuzzy_predict_actions(p_train, wear_train, torque_train, chrom)
        return compute_maintenance_cost(y_train, acts)

    scores = np.array([fitness(ind) for ind in pop])
    history = [float(scores.min())]

    for _ in range(n_gen):
        elite_idx = np.argsort(scores)[:2]
        new_pop = [pop[elite_idx[0]].copy(), pop[elite_idx[1]].copy()]
        while len(new_pop) < pop_size:
            t1 = rng.choice(pop_size, size=3, replace=False)
            pA = pop[t1[np.argmin(scores[t1])]]
            t2 = rng.choice(pop_size, size=3, replace=False)
            pB = pop[t2[np.argmin(scores[t2])]]

            if rng.random() < cx_rate:
                alpha = rng.random(len(pA))
                child = alpha * pA + (1.0 - alpha) * pB
            else:
                child = pA.copy()

            mut_mask = rng.random(len(child)) < mut_rate
            child = child + mut_mask * rng.normal(0.0, MUT_SCALES_7)
            new_pop.append(repair_7(child))

        pop = np.array(new_pop)
        scores = np.array([fitness(ind) for ind in pop])
        history.append(float(scores.min()))

    return pop[np.argmin(scores)].tolist(), history


def run_ga_no_fuzzy(p_train, y_train, pop_size=25, n_gen=30, seed=42):
    rng = np.random.default_rng(seed)
    pop = rng.uniform(0.01, 0.90, size=pop_size)

    def fitness(tau):
        acts = np.where(p_train >= tau, 2, 0)
        return compute_maintenance_cost(y_train, acts)

    scores = np.array([fitness(ind) for ind in pop])
    for _ in range(n_gen):
        elite_idx = np.argsort(scores)[:2]
        new_pop = [pop[elite_idx[0]], pop[elite_idx[1]]]
        while len(new_pop) < pop_size:
            t1 = rng.choice(pop_size, size=3, replace=False)
            pA = pop[t1[np.argmin(scores[t1])]]
            t2 = rng.choice(pop_size, size=3, replace=False)
            pB = pop[t2[np.argmin(scores[t2])]]
            child = 0.5 * (pA + pB)
            if rng.random() < 0.3:
                child += rng.normal(0.0, 0.05)
            new_pop.append(float(np.clip(child, 0.005, 0.95)))
        pop = np.array(new_pop)
        scores = np.array([fitness(ind) for ind in pop])

    return float(pop[np.argmin(scores)])


# ==============================================================================
# 4. Train or Load Cached Model & Dashboard Payload
# ==============================================================================
def action_matrix(y_true, acts):
    mat = [[0, 0, 0], [0, 0, 0]]
    for yt in (0, 1):
        for a in (0, 1, 2):
            mat[yt][a] = int(np.sum((y_true == yt) & (acts == a)))
    return mat


def load_or_train_system():
    if CACHE_FILE.exists():
        try:
            print(f"[NeuroGear AI] Loading cached Hybrid CI bundle from {CACHE_FILE.name}...")
            with open(CACHE_FILE, "rb") as f:
                return pickle.load(f)
        except Exception as e:
            print(f"[NeuroGear AI] Cache built on a different Python/sklearn version ({e}) — retraining cleanly (~45s)...")

    np.random.seed(SEED)
    if LOCAL_CSV.exists():
        print(f"[NeuroGear AI] Loading local dataset {LOCAL_CSV.name}...")
        df = pd.read_csv(LOCAL_CSV)
    else:
        print("[NeuroGear AI] Downloading UCI AI4I 2020 dataset (first run only)...")
        df = pd.read_csv(DATA_URL)
        df.to_csv(LOCAL_CSV, index=False)
        print(f"[NeuroGear AI] Saved local offline backup: {LOCAL_CSV.name}")

    df_clean = df.drop(columns=["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]).copy()
    df_clean["Type"] = df_clean["Type"].map({"L": 0, "M": 1, "H": 2})
    df_clean["Temp_diff [K]"] = df_clean["Process temperature [K]"] - df_clean["Air temperature [K]"]

    X = df_clean.drop(columns=["Machine failure"])
    y = df_clean["Machine failure"].values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    reactive_costs, reactive_missed = [], []
    base_costs, base_missed = [], []
    no_ea_costs, no_ea_missed = [], []
    no_fuzzy_costs, no_fuzzy_missed = [], []
    hybrid_costs, hybrid_missed = [], []
    mlp_accs, mlp_aucs, mlp_f1s, mlp_recalls, mlp_precisions = [], [], [], [], []
    ga_histories = []

    oof_p = np.zeros(len(y), dtype=float)
    oof_urgency = np.zeros(len(y), dtype=float)
    oof_action = np.zeros(len(y), dtype=int)

    last_mlp, last_scaler, best_params_f5 = None, None, None
    f5_baseline_mat, f5_hybrid_mat, f5_cm = None, None, None
    f5_roc = None
    f5_ga_data = None

    print("[NeuroGear AI] Training 5-Fold Hybrid CI (MLP + Mamdani Fuzzy + 7-Gene GA)... ~45s (first run only)")
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        X_train, X_test = X.iloc[train_idx].reset_index(drop=True), X.iloc[test_idx].reset_index(drop=True)
        y_train, y_test = y[train_idx], y[test_idx]

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        mlp = make_mlp(SEED + fold)
        mlp.fit(X_train_s, y_train)
        p_test = mlp.predict_proba(X_test_s)[:, 1]

        inner_pipe = Pipeline([("scaler", StandardScaler()), ("mlp", make_mlp(SEED + fold))])
        p_oof_train = cross_val_predict(inner_pipe, X_train, y_train, cv=5, method="predict_proba")[:, 1]

        wear_tr, torque_tr = X_train["Tool wear [min]"].values, X_train["Torque [Nm]"].values
        wear_te, torque_te = X_test["Tool wear [min]"].values, X_test["Torque [Nm]"].values

        reactive_costs.append(compute_maintenance_cost(y_test, np.zeros_like(y_test)))
        reactive_missed.append(int(y_test.sum()))

        y_pred_base = (p_test >= 0.5).astype(int)
        act_base = np.where(y_pred_base == 1, 2, 0)
        base_costs.append(compute_maintenance_cost(y_test, act_base))
        base_missed.append(int(np.sum((act_base == 0) & (y_test == 1))))
        mlp_accs.append(float(accuracy_score(y_test, y_pred_base)))
        mlp_aucs.append(float(roc_auc_score(y_test, p_test)))
        mlp_f1s.append(float(f1_score(y_test, y_pred_base)))
        mlp_recalls.append(float(recall_score(y_test, y_pred_base)))
        mlp_precisions.append(float(precision_score(y_test, y_pred_base, zero_division=0)))

        _, act_no_ea = fuzzy_predict_actions(p_test, wear_te, torque_te, HAND_7)
        no_ea_costs.append(compute_maintenance_cost(y_test, act_no_ea))
        no_ea_missed.append(int(np.sum((act_no_ea == 0) & (y_test == 1))))

        best_tau = run_ga_no_fuzzy(p_oof_train, y_train, seed=100 + fold)
        act_no_fuzzy = np.where(p_test >= best_tau, 2, 0)
        no_fuzzy_costs.append(compute_maintenance_cost(y_test, act_no_fuzzy))
        no_fuzzy_missed.append(int(np.sum((act_no_fuzzy == 0) & (y_test == 1))))

        best_params, hist = run_ga_fuzzy_7(p_oof_train, wear_tr, torque_tr, y_train, seed=200 + fold)
        urg_h, act_h = fuzzy_predict_actions(p_test, wear_te, torque_te, best_params)
        hybrid_costs.append(compute_maintenance_cost(y_test, act_h))
        hybrid_missed.append(int(np.sum((act_h == 0) & (y_test == 1))))
        ga_histories.append(hist)

        oof_p[test_idx] = p_test
        oof_urgency[test_idx] = urg_h
        oof_action[test_idx] = act_h

        if fold == 5:
            last_mlp, last_scaler = mlp, scaler
            best_params_f5 = best_params
            f5_baseline_mat = action_matrix(y_test, act_base)
            f5_hybrid_mat = action_matrix(y_test, act_h)
            f5_cm = confusion_matrix(y_test, y_pred_base).tolist()

            fpr, tpr, _ = roc_curve(y_test, p_test)
            # Downsample ROC curve cleanly to ~40 points for crisp charting
            idx_roc = np.linspace(0, len(fpr) - 1, min(45, len(fpr)), dtype=int)
            f5_roc = {
                "fpr": [round(float(fpr[i]), 4) for i in idx_roc],
                "tpr": [round(float(tpr[i]), 4) for i in idx_roc],
            }
            f5_ga_data = {
                "p_oof_train": p_oof_train,
                "wear_tr": wear_tr,
                "torque_tr": torque_tr,
                "y_train": y_train,
                "p_test": p_test,
                "wear_te": wear_te,
                "torque_te": torque_te,
                "y_test": y_test,
            }

        print(f"  Fold {fold}/5 complete | Full Hybrid Cost: RM {hybrid_costs[-1]:,.0f}")

    # Explorer dataframe (all 10,000 real records + OOF Hybrid CI decisions)
    explorer_df = pd.DataFrame({
        "id": df["Product ID"].values,
        "type": df["Type"].values,
        "air_temp": df["Air temperature [K]"].round(1).values,
        "process_temp": df["Process temperature [K]"].round(1).values,
        "temp_diff": (df["Process temperature [K]"] - df["Air temperature [K]"]).round(1).values,
        "rpm": df["Rotational speed [rpm]"].astype(int).values,
        "torque": df["Torque [Nm]"].round(1).values,
        "tool_wear": df["Tool wear [min]"].astype(int).values,
        "actual_failure": y.astype(int),
        "p_fail": np.round(oof_p * 100.0, 2),
        "urgency": np.round(oof_urgency, 1),
        "action": oof_action.astype(int),
    })

    # Precomputed distributions
    torque_bins = np.linspace(5, 75, 15)
    t_norm_hist, _ = np.histogram(df.loc[df["Machine failure"] == 0, "Torque [Nm]"], bins=torque_bins, density=True)
    t_fail_hist, _ = np.histogram(df.loc[df["Machine failure"] == 1, "Torque [Nm]"], bins=torque_bins, density=True)
    torque_labels = [f"{int(torque_bins[i])}-{int(torque_bins[i+1])}" for i in range(len(torque_bins) - 1)]

    wear_bins = np.linspace(0, 250, 11)
    wear_labels = [f"{int(wear_bins[i])}-{int(wear_bins[i+1])}" for i in range(len(wear_bins) - 1)]
    wear_fail_rates = []
    for i in range(len(wear_bins) - 1):
        mask = (df["Tool wear [min]"] >= wear_bins[i]) & (df["Tool wear [min]"] < wear_bins[i + 1])
        wear_fail_rates.append(round(float(df.loc[mask, "Machine failure"].mean() * 100) if mask.any() else 0.0, 2))

    # Probability distribution buckets
    p_bins = [0, 5, 15, 35, 65, 100.01]
    p_labels = ["0-5%", "5-15%", "15-35%", "35-65%", "65-100%"]
    p_counts = [int(((oof_p * 100 >= p_bins[i]) & (oof_p * 100 < p_bins[i + 1])).sum()) for i in range(len(p_labels))]

    type_stats = []
    for t_code, t_name in [("L", "Low (L)"), ("M", "Medium (M)"), ("H", "High (H)")]:
        sub = explorer_df[explorer_df["type"] == t_code]
        type_stats.append({
            "type": t_name,
            "code": t_code,
            "total": int(len(sub)),
            "failures": int(sub["actual_failure"].sum()),
            "failure_rate": round(float(sub["actual_failure"].mean() * 100), 2),
            "immediate": int((sub["action"] == 2).sum()),
            "inspect": int((sub["action"] == 1).sum()),
        })

    failure_modes = [
        {"name": "Heat Dissipation (HDF)", "count": int(df["HDF"].sum())},
        {"name": "Overstrain (OSF)", "count": int(df["OSF"].sum())},
        {"name": "Power Failure (PWF)", "count": int(df["PWF"].sum())},
        {"name": "Tool Wear (TWF)", "count": int(df["TWF"].sum())},
        {"name": "Random (RNF)", "count": int(df["RNF"].sum())},
    ]

    reactive_mean = float(np.mean(reactive_costs))
    ablation = [
        {
            "model": "Reactive (Do Nothing)",
            "short": "Reactive",
            "mean_cost": round(reactive_mean, 2),
            "std_cost": round(float(np.std(reactive_costs)), 2),
            "saved_pct": 0.0,
            "missed_mean": round(float(np.mean(reactive_missed)), 1),
            "missed_std": round(float(np.std(reactive_missed)), 1),
        },
        {
            "model": "Baseline: MLP Only (p >= 0.5)",
            "short": "Baseline MLP",
            "mean_cost": round(float(np.mean(base_costs)), 2),
            "std_cost": round(float(np.std(base_costs)), 2),
            "saved_pct": round((reactive_mean - float(np.mean(base_costs))) / reactive_mean * 100, 2),
            "missed_mean": round(float(np.mean(base_missed)), 1),
            "missed_std": round(float(np.std(base_missed)), 1),
        },
        {
            "model": "Reduced 1: MLP + Fuzzy (No EA)",
            "short": "No EA (Fuzzy)",
            "mean_cost": round(float(np.mean(no_ea_costs)), 2),
            "std_cost": round(float(np.std(no_ea_costs)), 2),
            "saved_pct": round((reactive_mean - float(np.mean(no_ea_costs))) / reactive_mean * 100, 2),
            "missed_mean": round(float(np.mean(no_ea_missed)), 1),
            "missed_std": round(float(np.std(no_ea_missed)), 1),
        },
        {
            "model": "Reduced 2: MLP + GA (No Fuzzy)",
            "short": "No Fuzzy (GA)",
            "mean_cost": round(float(np.mean(no_fuzzy_costs)), 2),
            "std_cost": round(float(np.std(no_fuzzy_costs)), 2),
            "saved_pct": round((reactive_mean - float(np.mean(no_fuzzy_costs))) / reactive_mean * 100, 2),
            "missed_mean": round(float(np.mean(no_fuzzy_missed)), 1),
            "missed_std": round(float(np.std(no_fuzzy_missed)), 1),
        },
        {
            "model": "Full Hybrid: MLP + Fuzzy + GA",
            "short": "Full Hybrid",
            "mean_cost": round(float(np.mean(hybrid_costs)), 2),
            "std_cost": round(float(np.std(hybrid_costs)), 2),
            "saved_pct": round((reactive_mean - float(np.mean(hybrid_costs))) / reactive_mean * 100, 2),
            "missed_mean": round(float(np.mean(hybrid_missed)), 1),
            "missed_std": round(float(np.std(hybrid_missed)), 1),
        },
    ]

    sensor_cols = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
    grp = df.groupby("Machine failure")[sensor_cols].mean().round(2)
    sensor_summary = [
        {"feature": col, "normal": float(grp.loc[0, col]), "failed": float(grp.loc[1, col])}
        for col in sensor_cols
    ]

    dataset_info = {
        "name": "AI4I 2020 Predictive Maintenance Dataset (UCI)",
        "rows": int(len(df)),
        "raw_cols": int(df.shape[1]),
        "clean_features": 7,
        "missing_total": int(df.isnull().sum().sum()),
        "columns": [
            {
                "name": col,
                "dtype": str(df[col].dtype),
                "missing": int(df[col].isnull().sum()),
                "role": (
                    "Target (y)" if col == "Machine failure"
                    else "Dropped (ID)" if col in ("UDI", "Product ID")
                    else "Dropped (Leakage Sub-Label)" if col in ("TWF", "HDF", "PWF", "OSF", "RNF")
                    else "Input Feature (X)"
                ),
            }
            for col in df.columns
        ],
        "sensor_summary": sensor_summary,
        "preview": df.head(12).to_dict(orient="records"),
    }

    payload = {
        "kpis": {
            "total_machines": int(len(df)),
            "total_failures": int(y.sum()),
            "failure_rate_pct": round(float(y.mean() * 100), 2),
            "accuracy": round(float(np.mean(mlp_accs) * 100), 2),
            "accuracy_std": round(float(np.std(mlp_accs) * 100), 2),
            "precision": round(float(np.mean(mlp_precisions) * 100), 2),
            "precision_std": round(float(np.std(mlp_precisions) * 100), 2),
            "recall": round(float(np.mean(mlp_recalls) * 100), 2),
            "recall_std": round(float(np.std(mlp_recalls) * 100), 2),
            "f1_score": round(float(np.mean(mlp_f1s) * 100), 2),
            "f1_std": round(float(np.std(mlp_f1s) * 100), 2),
            "roc_auc": round(float(np.mean(mlp_aucs) * 100), 2),
            "roc_auc_std": round(float(np.std(mlp_aucs) * 100), 2),
            "hybrid_cost": round(float(np.mean(hybrid_costs)), 2),
            "hybrid_std": round(float(np.std(hybrid_costs)), 2),
            "reactive_cost": round(reactive_mean, 2),
            "cost_saved_pct": ablation[4]["saved_pct"],
            "cost_saved_rm": round(reactive_mean - float(np.mean(hybrid_costs)), 2),
            "high_priority_total": int((oof_action == 2).sum()),
            "action_counts": {
                "no_action": int((oof_action == 0).sum()),
                "inspect": int((oof_action == 1).sum()),
                "immediate": int((oof_action == 2).sum()),
            },
        },
        "ablation": ablation,
        "type_stats": type_stats,
        "failure_modes": failure_modes,
        "torque_dist": {
            "labels": torque_labels,
            "normal": [round(float(v), 4) for v in t_norm_hist],
            "failed": [round(float(v), 4) for v in t_fail_hist],
        },
        "wear_risk": {"labels": wear_labels, "rates": wear_fail_rates},
        "prob_dist": {"labels": p_labels, "counts": p_counts},
        "ga_convergence": {
            "generations": list(range(len(ga_histories[0]))),
            "mean_cost_k": [round(float(v) / 1000.0, 2) for v in np.mean(ga_histories, axis=0)],
            "folds_k": [[round(float(v) / 1000.0, 2) for v in h] for h in ga_histories],
        },
        "mlp_loss": [round(float(v), 5) for v in last_mlp.loss_curve_],
        "roc_curve": f5_roc,
        "confusion_matrix": f5_cm,
        "params": {
            "names": ["p1", "p2", "p3", "w1 (min)", "w2 (min)", "t1 (Nm)", "t2 (Nm)"],
            "hand": HAND_7,
            "ga": [round(float(v), 3) for v in best_params_f5],
        },
        "matrices": {"baseline": f5_baseline_mat, "hybrid": f5_hybrid_mat},
        "top_risk": explorer_df.sort_values(["urgency", "p_fail"], ascending=False).head(10).to_dict(orient="records"),
        "dataset": dataset_info,
    }

    bundle = {
        "mlp": last_mlp,
        "scaler": last_scaler,
        "best_params": best_params_f5,
        "f5_ga_data": f5_ga_data,
        "payload": payload,
        "explorer_df": explorer_df,
    }
    with open(CACHE_FILE, "wb") as f:
        pickle.dump(bundle, f)
    print(f"[NeuroGear AI] Cached trained model to {CACHE_FILE.name} (future launches take <1 second!).")
    return bundle


# ==============================================================================
# 5. Live HTTP Server (Serves SaaS Frontend + Real-Time Python AI APIs)
# ==============================================================================
SYSTEM = None


class NeuroGearHandler(BaseHTTPRequestHandler):
    def _send_json(self, data, status=200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            html = HTML_FILE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if parsed.path == "/api/dashboard":
            payload = dict(SYSTEM["payload"])
            df_e = SYSTEM["explorer_df"]
            payload["top_inspect"] = (
                df_e[df_e["action"] == 1]
                .sort_values(["urgency", "p_fail"], ascending=False)
                .head(10)
                .to_dict(orient="records")
            )
            self._send_json(payload)
            return

        if parsed.path == "/api/machines":
            qs = parse_qs(parsed.query)
            df_e = SYSTEM["explorer_df"]

            search = qs.get("search", [""])[0].strip().lower()
            m_type = qs.get("type", ["ALL"])[0]
            action = qs.get("action", ["ALL"])[0]
            status = qs.get("status", ["ALL"])[0]
            min_torque = float(qs.get("min_torque", [0])[0])
            min_wear = float(qs.get("min_wear", [0])[0])
            sort_by = qs.get("sort", ["urgency"])[0]
            if sort_by not in ("urgency", "p_fail", "torque", "tool_wear"):
                sort_by = "urgency"

            mask = (df_e["torque"] >= min_torque) & (df_e["tool_wear"] >= min_wear)
            if search:
                mask &= df_e["id"].str.lower().str.contains(search, na=False)
            if m_type != "ALL":
                mask &= (df_e["type"] == m_type)
            if action != "ALL":
                mask &= (df_e["action"] == int(action))
            if status != "ALL":
                mask &= (df_e["actual_failure"] == int(status))

            sub = df_e[mask]
            total = int(len(sub))
            failures = int(sub["actual_failure"].sum()) if total else 0
            cost_hybrid = compute_maintenance_cost(sub["actual_failure"].values, sub["action"].values) if total else 0.0
            cost_reactive = compute_maintenance_cost(sub["actual_failure"].values, np.zeros(total, dtype=int)) if total else 0.0

            rows = sub.sort_values([sort_by, "p_fail"], ascending=False).head(60).to_dict(orient="records")
            self._send_json({
                "summary": {
                    "count": total,
                    "failures": failures,
                    "failure_rate": round(failures / total * 100, 2) if total else 0.0,
                    "avg_torque": round(float(sub["torque"].mean()), 1) if total else 0.0,
                    "avg_wear": round(float(sub["tool_wear"].mean()), 1) if total else 0.0,
                    "hybrid_cost": round(cost_hybrid, 2),
                    "reactive_cost": round(cost_reactive, 2),
                },
                "rows": rows,
            })
            return

        self.send_error(404, "Endpoint not found")

    def do_POST(self):
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        body = json.loads(raw.decode("utf-8"))

        if parsed.path == "/api/predict":
            m_type = body.get("type", "M")
            air_temp = float(body.get("air_temp", 300.0))
            process_temp = float(body.get("process_temp", 310.0))
            rpm = float(body.get("rpm", 1500.0))
            torque = float(body.get("torque", 40.0))
            tool_wear = float(body.get("tool_wear", 100.0))
            use_ga = bool(body.get("use_ga", True))

            type_code = {"L": 0, "M": 1, "H": 2}[m_type]
            temp_diff = process_temp - air_temp

            sample = pd.DataFrame([{
                "Type": type_code,
                "Air temperature [K]": air_temp,
                "Process temperature [K]": process_temp,
                "Rotational speed [rpm]": rpm,
                "Torque [Nm]": torque,
                "Tool wear [min]": tool_wear,
                "Temp_diff [K]": temp_diff,
            }])

            p_fail = SYSTEM["mlp"].predict_proba(SYSTEM["scaler"].transform(sample))[:, 1]
            params = SYSTEM["best_params"] if use_ga else HAND_7
            urgency, action, det = fuzzy_predict_detailed(
                p_fail, np.array([tool_wear]), np.array([torque]), params
            )

            act_int = int(action[0])
            power_w = round(torque * rpm * 2.0 * np.pi / 60.0, 1)
            overstrain = round(torque * tool_wear, 1)

            self._send_json({
                "p_fail_pct": round(float(p_fail[0] * 100.0), 2),
                "mlp_class": int(p_fail[0] >= 0.5),
                "urgency": round(float(urgency[0]), 1),
                "action": act_int,
                "action_label": ACTION_LABELS[act_int],
                "temp_diff": round(temp_diff, 1),
                "power_w": power_w,
                "overstrain": overstrain,
                "params_used": [round(float(v), 3) for v in params],
                "memberships": {k: round(float(v[0] * 100), 1) for k, v in det["memberships"].items()},
                "agg_curve": [round(float(v), 4) for v in det["agg"][0]],
                "rules": {
                    "R1: IF p_fail is High THEN Urgency is Critical": round(float(det["rules"]["r1"][0] * 100), 1),
                    "R2: IF p_fail is Med AND (Wear High OR Torque High) THEN Critical": round(float(det["rules"]["r2"][0] * 100), 1),
                    "R3: IF p_fail is Med AND Wear Low AND Torque Normal THEN Moderate": round(float(det["rules"]["r3"][0] * 100), 1),
                    "R4: IF p_fail is Low AND Wear High AND Torque High THEN Moderate": round(float(det["rules"]["r4"][0] * 100), 1),
                    "R5: IF p_fail is Low AND (Wear Low OR Torque Normal) THEN Low": round(float(det["rules"]["r5"][0] * 100), 1),
                },
            })
            return

        if parsed.path == "/api/run_ga":
            pop_size = int(np.clip(int(body.get("pop_size", 40)), 15, 70))
            n_gen = int(np.clip(int(body.get("n_gen", 45)), 10, 70))
            cx_rate = float(np.clip(float(body.get("cx_rate", 0.80)), 0.1, 1.0))
            mut_rate = float(np.clip(float(body.get("mut_rate", 0.25)), 0.05, 0.8))
            seed = int(body.get("seed", 205))

            t0 = time.perf_counter()
            d = SYSTEM["f5_ga_data"]
            best_p, hist = run_ga_fuzzy_7(
                d["p_oof_train"], d["wear_tr"], d["torque_tr"], d["y_train"],
                pop_size=pop_size, n_gen=n_gen, cx_rate=cx_rate, mut_rate=mut_rate, seed=seed
            )
            _, act_te = fuzzy_predict_actions(d["p_test"], d["wear_te"], d["torque_te"], best_p)
            test_cost = compute_maintenance_cost(d["y_test"], act_te)
            missed = int(np.sum((act_te == 0) & (d["y_test"] == 1)))
            elapsed = round(time.perf_counter() - t0, 2)

            self._send_json({
                "elapsed_sec": elapsed,
                "best_train_cost": round(hist[-1], 2),
                "test_cost": round(test_cost, 2),
                "test_missed": missed,
                "best_params": [round(float(v), 3) for v in best_p],
                "generations": list(range(len(hist))),
                "history_k": [round(float(v) / 1000.0, 2) for v in hist],
            })
            return

        if parsed.path == "/api/batch_predict":
            rows = body.get("rows", [])[:200]
            if not rows:
                self._send_json({"error": "No rows supplied"}, status=400)
                return

            df_in = pd.DataFrame(rows)
            try:
                type_map = {"L": 0, "M": 1, "H": 2}
                t_vals = df_in["Type"].astype(str).str.strip().str.upper().map(type_map).fillna(1).astype(int)
                air = pd.to_numeric(df_in["Air temperature [K]"], errors="coerce").fillna(300.0)
                proc = pd.to_numeric(df_in["Process temperature [K]"], errors="coerce").fillna(310.0)
                rpm = pd.to_numeric(df_in["Rotational speed [rpm]"], errors="coerce").fillna(1500.0)
                torque = pd.to_numeric(df_in["Torque [Nm]"], errors="coerce").fillna(40.0)
                wear = pd.to_numeric(df_in["Tool wear [min]"], errors="coerce").fillna(100.0)
            except KeyError as e:
                self._send_json({"error": f"Missing required CSV column: {e}"}, status=400)
                return

            feat = pd.DataFrame({
                "Type": t_vals,
                "Air temperature [K]": air,
                "Process temperature [K]": proc,
                "Rotational speed [rpm]": rpm,
                "Torque [Nm]": torque,
                "Tool wear [min]": wear,
                "Temp_diff [K]": proc - air,
            })
            p_fail = SYSTEM["mlp"].predict_proba(SYSTEM["scaler"].transform(feat))[:, 1]
            urg, act = fuzzy_predict_actions(p_fail, wear.values, torque.values, SYSTEM["best_params"])

            scored = []
            for i in range(len(feat)):
                scored.append({
                    "id": str(df_in.iloc[i].get("Product ID", f"ROW-{i+1}")),
                    "type": str(df_in.iloc[i].get("Type", "M")),
                    "torque": round(float(torque.iloc[i]), 1),
                    "tool_wear": int(wear.iloc[i]),
                    "p_fail": round(float(p_fail[i] * 100), 2),
                    "urgency": round(float(urg[i]), 1),
                    "action": int(act[i]),
                })

            self._send_json({
                "total": len(scored),
                "counts": [int((act == 0).sum()), int((act == 1).sum()), int((act == 2).sum())],
                "scored": scored[:50],
            })
            return

        self.send_error(404, "Endpoint not found")


def main():
    global SYSTEM
    SYSTEM = load_or_train_system()
    if "--build-cache" in sys.argv:
        print("[NeuroGear AI] Build-time model cache complete. Ready for instant cloud startup!")
        return
    url = f"http://{HOST}:{PORT}"
    print("\n============================================================")
    print("  NEUROGEAR AI — Predictive Maintenance Platform is LIVE!")
    print(f"  Open in browser: {url}")
    print("  Press Ctrl+C in VS Code terminal to stop.")
    print("============================================================\n")

    if not IS_CLOUD:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    server = HTTPServer((HOST, PORT), NeuroGearHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[NeuroGear AI] Server stopped cleanly.")
        server.server_close()


if __name__ == "__main__":
    main()
