# pipeline.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import confusion_matrix, classification_report, f1_score, log_loss
from config import RANDOM_STATE, CLASS_ORDER, MAX_ITER_DEFAULT

def _evaluate_and_report(clf, reg, X_eval, y_eval, eval_df, features, phase_name):
    """Helper to run metrics, location regression, and E2E for any test set."""
    labels = [c for c in CLASS_ORDER if c in eval_df["fault_type"].unique()]
    y_pred = clf.predict(X_eval)
    
    print(f"\n{'='*70}\n{phase_name} — CONFUSION MATRIX\n{'='*70}")
    print(pd.DataFrame(confusion_matrix(y_eval, y_pred, labels=labels), index=labels, columns=labels))
    print(classification_report(y_eval, y_pred, labels=labels, zero_division=0))
    
    macro_f1 = f1_score(y_eval, y_pred, labels=labels, average="macro", zero_division=0)
    
    # Location Regressor
    eval_fault = eval_df[eval_df["is_faulted"] == 1].copy()
    y_reg_pred = np.clip(reg.predict(eval_fault[features]), 0.0, 100.0)
    abs_err = np.abs(y_reg_pred - eval_fault["location_percent"].values)
    print(f"Location MAE: {abs_err.mean():.3f} %")
    
    # E2E
    eval_pred_df = eval_df.copy()
    eval_pred_df["pred_fault_type"] = y_pred
    eval_pred_df["pred_loc"] = np.nan
    mask = eval_pred_df["pred_fault_type"] != "None"
    if mask.any():
        eval_pred_df.loc[mask, "pred_loc"] = np.clip(reg.predict(eval_pred_df.loc[mask, features]), 0.0, 100.0)
    
    detected = (eval_pred_df["is_faulted"] == 1) & (eval_pred_df["pred_fault_type"] != "None")
    e2e_mae = np.nan
    if detected.any():
        e2e_mae = np.abs(eval_pred_df.loc[detected, "pred_loc"] - eval_pred_df.loc[detected, "location_percent"]).mean()
        print(f"E2E Location MAE: {e2e_mae:.3f} % (Detected {detected.sum()}/{eval_pred_df['is_faulted'].sum()})")
    
    return {"macro_f1": macro_f1, "reg_mae": abs_err.mean(), "e2e_mae": e2e_mae}

def run_validation_phase(train_df, val_df, features, name):
    """Phase 1: Plot convergence, sweep C, validate."""
    X_tr, y_tr = train_df[features], train_df["fault_type"]
    X_val, y_val = val_df[features], val_df["fault_type"]
    
    # Convergence Plot
    iters = [1, 5, 10, 20, 50, 100, 150, 300, 500]
    t_loss, v_loss = [], []
    for it in iters:
        clf = Pipeline([("scaler", StandardScaler()), ("logreg", LogisticRegression(max_iter=it, class_weight="balanced", random_state=RANDOM_STATE))])
        clf.fit(X_tr, y_tr)
        t_loss.append(log_loss(y_tr, clf.predict_proba(X_tr)))
        v_loss.append(log_loss(y_val, clf.predict_proba(X_val)))
        
    plt.figure(figsize=(8, 4))
    plt.plot(iters, t_loss, marker='o', label='Train'); plt.plot(iters, v_loss, marker='s', label='Val')
    plt.title(f"{name}: Loss vs Iterations"); plt.xscale('log'); plt.legend(); plt.show()

    # Sweep C
    clf = Pipeline([("scaler", StandardScaler()), ("logreg", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=RANDOM_STATE))])
    print(f"\n--- {name}: C Sweep ---")
    for C in [0.01, 0.1, 1.0, 10.0, 100.0]:
        clf.set_params(logreg__C=C); clf.fit(X_tr, y_tr)
        f1 = f1_score(y_val, clf.predict(X_val), average="macro", zero_division=0)
        print(f"C={C:>5}: Val Macro F1 = {f1:.4f}")

def run_test_phase(train_df, test_df, features, name, chosen_c, max_iter=MAX_ITER_DEFAULT):
    """Phase 2: Train on Train+Val, test on original test split."""
    X_tr, y_tr = train_df[features], train_df["fault_type"]
    clf = Pipeline([("scaler", StandardScaler()), ("logreg", LogisticRegression(C=chosen_c, max_iter=max_iter, class_weight="balanced", random_state=RANDOM_STATE))])
    clf.fit(X_tr, y_tr)
    
    reg = Pipeline([("scaler", StandardScaler()), ("linreg", LinearRegression())])
    reg.fit(train_df[train_df["is_faulted"] == 1][features], train_df[train_df["is_faulted"] == 1]["location_percent"])
    
    return _evaluate_and_report(clf, reg, test_df[features], test_df["fault_type"], test_df, features, f"{name} (Original Test)")

def run_new_network_test(full_df, new_test_df, features, name, chosen_c, max_iter=MAX_ITER_DEFAULT):
    """Phase 3: Train on ALL data, test on new network topology."""
    X_tr, y_tr = full_df[features], full_df["fault_type"]
    clf = Pipeline([("scaler", StandardScaler()), ("logreg", LogisticRegression(C=chosen_c, max_iter=max_iter, class_weight="balanced", random_state=RANDOM_STATE))])
    clf.fit(X_tr, y_tr)
    
    reg = Pipeline([("scaler", StandardScaler()), ("linreg", LinearRegression())])
    reg.fit(full_df[full_df["is_faulted"] == 1][features], full_df[full_df["is_faulted"] == 1]["location_percent"])
    
    return _evaluate_and_report(clf, reg, new_test_df[features], new_test_df["fault_type"], new_test_df, features, f"{name} (New Network)")
