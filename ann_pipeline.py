# ann_pipeline.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, classification_report, f1_score
from sklearn.decomposition import PCA # <-- ADDED PCA IMPORT
from config import CLASS_ORDER, RANDOM_STATE

def build_ann(input_dim, task, activation):
    model = Sequential([
        Input(shape=(input_dim,)), 
        Dense(8, activation=activation),
        Dense(16, activation=activation),
        Dense(6 if task == 'classification' else 1, 
              activation='softmax' if task == 'classification' else 'linear')
    ])
    
    if task == 'classification':
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    else:
        model.compile(optimizer='adam', loss='mae', metrics=['mae'])
    
    return model

def run_ann_validation_phase(train_df, val_df, features, name, activation):
    print(f"\n{'='*70}")
    print(f"PHASE 1 PCA+ANN: {name} | Activation: {activation.upper()}")
    print(f"{'='*70}")

    X_tr_raw = train_df[features].apply(pd.to_numeric, errors='coerce').fillna(0)
    X_val_raw = val_df[features].apply(pd.to_numeric, errors='coerce').fillna(0)
    
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr_raw)
    X_val_scaled = scaler.transform(X_val_raw)

    # -------------------------
    pca = PCA(n_components=0.95, random_state=RANDOM_STATE)
    X_tr = np.asarray(pca.fit_transform(X_tr_scaled), dtype=np.float32)
    X_val = np.asarray(pca.transform(X_val_scaled), dtype=np.float32)
    n_components = X_tr.shape[1]
    print(f"PCA reduced {len(features)} features to {n_components} components (95% variance).")
    # ----------------------

    le = LabelEncoder()
    le.fit(CLASS_ORDER)
    y_tr_clf = le.transform(train_df["fault_type"])
    y_val_clf = le.transform(val_df["fault_type"])

    class_weights = compute_class_weight('balanced', classes=np.unique(y_tr_clf), y=y_tr_clf)
    class_weight_dict = dict(enumerate(class_weights))

    print("\nTraining Classification ANN...")
    clf_ann = build_ann(n_components, 'classification', activation) # <-- Changed to n_components
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1)
    
    history_clf = clf_ann.fit(
        X_tr, y_tr_clf,
        validation_data=(X_val, y_val_clf),
        epochs=50, batch_size=64, 
        class_weight=class_weight_dict,
        callbacks=[early_stop], verbose=0 
    )
    print(f"Classification stopped at epoch {len(history_clf.history['loss'])}")

    print("\nTraining Regression ANN (Location)...")
    
    train_is_faulted = pd.to_numeric(train_df["is_faulted"], errors='coerce').fillna(0).astype(int)
    val_is_faulted = pd.to_numeric(val_df["is_faulted"], errors='coerce').fillna(0).astype(int)
    
    reg_tr_mask = (train_is_faulted == 1).values
    reg_val_mask = (val_is_faulted == 1).values
    
    X_tr_reg = X_tr[reg_tr_mask]
    y_tr_reg = pd.to_numeric(train_df.loc[reg_tr_mask, "location_percent"], errors='coerce').fillna(0).to_numpy(dtype=np.float32).ravel()
    
    X_val_reg = X_val[reg_val_mask]
    y_val_reg = pd.to_numeric(val_df.loc[reg_val_mask, "location_percent"], errors='coerce').fillna(0).to_numpy(dtype=np.float32).ravel()

    reg_ann = build_ann(n_components, 'regression', activation) 
    early_stop_reg = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1)
    
    history_reg = reg_ann.fit(
        X_tr_reg, y_tr_reg,
        validation_data=(X_val_reg, y_val_reg),
        epochs=125, batch_size=64, 
        callbacks=[early_stop_reg], verbose=0
    )
    print(f"Regression stopped at epoch {len(history_reg.history['loss'])}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(history_clf.history['loss'], label='Train Loss')
    ax1.plot(history_clf.history['val_loss'], label='Val Loss')
    ax1.set_title(f'{name} ({activation.capitalize()}): Class Loss')
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss'); ax1.legend()

    ax2.plot(history_reg.history['loss'], label='Train MAE')
    ax2.plot(history_reg.history['val_loss'], label='Val MAE')
    ax2.set_title(f'{name} ({activation.capitalize()}): Location MAE')
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('MAE (%)'); ax2.legend()
    plt.tight_layout(); plt.show()

    y_pred_probs = clf_ann.predict(X_val, verbose=0)
    y_pred_clf = np.argmax(y_pred_probs, axis=1)
    labels = list(range(len(CLASS_ORDER)))
    
    print(f"\n--- {name} ({activation}) Validation Results ---")
    cm = confusion_matrix(y_val_clf, y_pred_clf, labels=labels)
    print(pd.DataFrame(cm, index=CLASS_ORDER, columns=CLASS_ORDER))
    print("\n")
    print(classification_report(y_val_clf, y_pred_clf, labels=labels, target_names=CLASS_ORDER, zero_division=0))
    
    y_pred_reg = reg_ann.predict(X_val_reg, verbose=0).flatten()
    mae = np.mean(np.abs(y_pred_reg - y_val_reg))
    print(f"Location MAE: {mae:.3f} %")

    return {
        "feature_set": name,
        "activation": activation,
        "macro_f1": f1_score(y_val_clf, y_pred_clf, labels=labels, average="macro", zero_division=0),
        "reg_mae": mae
    }

def _ann_evaluate_and_report(clf, reg, scaler, pca, le, test_df, features, phase_name): # <-- Added pca to signature
    print(f"\n{'='*70}\n{phase_name} — CONFUSION MATRIX\n{'='*70}")
    
    X_test_raw = test_df[features].apply(pd.to_numeric, errors='coerce').fillna(0)
    X_test_scaled = scaler.transform(X_test_raw)
    X_test = np.asarray(pca.transform(X_test_scaled), dtype=np.float32) # <-- Apply PCA
    
    y_true_clf = le.transform(test_df["fault_type"])
    y_pred_probs = clf.predict(X_test, verbose=0)
    y_pred_clf = np.argmax(y_pred_probs, axis=1)
    
    labels = list(range(len(CLASS_ORDER)))
    cm = confusion_matrix(y_true_clf, y_pred_clf, labels=labels)
    print(pd.DataFrame(cm, index=CLASS_ORDER, columns=CLASS_ORDER))
    print(classification_report(y_true_clf, y_pred_clf, labels=labels, target_names=CLASS_ORDER, zero_division=0))
    
    macro_f1 = f1_score(y_true_clf, y_pred_clf, labels=labels, average="macro", zero_division=0)
    
    is_faulted = pd.to_numeric(test_df["is_faulted"], errors='coerce').fillna(0).astype(int).values
    faulted_mask = is_faulted == 1
    
    if faulted_mask.sum() > 0:
        X_test_fault = X_test[faulted_mask]
        y_true_loc = pd.to_numeric(test_df.loc[faulted_mask, "location_percent"], errors='coerce').fillna(0).values.astype(np.float32)
        y_pred_reg = reg.predict(X_test_fault, verbose=0).flatten()
        abs_err = np.abs(y_pred_reg - y_true_loc)
        print(f"Location MAE: {abs_err.mean():.3f} %")
    else:
        print("No faulted cases in test set.")
        abs_err = np.array([np.nan])
    
    test_pred_df = test_df.copy()
    test_pred_df["pred_fault_type"] = le.inverse_transform(y_pred_clf)
    test_pred_df["pred_loc"] = np.nan
    mask = test_pred_df["pred_fault_type"] != "None"
    
    if mask.any():
        X_mask = X_test[mask.values]
        test_pred_df.loc[mask, "pred_loc"] = np.clip(reg.predict(X_mask, verbose=0).flatten(), 0.0, 100.0)
    
    detected = (test_pred_df["is_faulted"] == 1) & (test_pred_df["pred_fault_type"] != "None")
    e2e_mae = np.nan
    if detected.any():
        e2e_mae = np.abs(test_pred_df.loc[detected, "pred_loc"] - pd.to_numeric(test_pred_df.loc[detected, "location_percent"], errors='coerce')).mean()
        print(f"E2E Location MAE: {e2e_mae:.3f} % (Detected {detected.sum()}/{test_pred_df['is_faulted'].sum()})")
    
    return {"macro_f1": macro_f1, "reg_mae": abs_err.mean(), "e2e_mae": e2e_mae}

def run_ann_heldout_test(train_full_df, test_df, features, name, clf_act, reg_act):
    print(f"\n{'='*70}")
    print(f"TESTING ON 15% HELD-OUT DATA (PCA): {name}")
    print(f"Clf Activation: {clf_act.upper()} | Reg Activation: {reg_act.upper()}")
    print(f"{'='*70}")
    
    scaler = StandardScaler()
    X_tr_raw = train_full_df[features].apply(pd.to_numeric, errors='coerce').fillna(0)
    X_tr_scaled = scaler.fit_transform(X_tr_raw)
    
    pca = PCA(n_components=0.95, random_state=RANDOM_STATE) 
    X_tr = np.asarray(pca.fit_transform(X_tr_scaled), dtype=np.float32)
    n_components = X_tr.shape[1]
    
    le = LabelEncoder()
    le.fit(CLASS_ORDER)
    y_tr_clf = le.transform(train_full_df["fault_type"])
    
    class_weights = compute_class_weight('balanced', classes=np.unique(y_tr_clf), y=y_tr_clf)
    class_weight_dict = dict(enumerate(class_weights))
    
    clf = build_ann(n_components, 'classification', clf_act) 
    clf.fit(X_tr, y_tr_clf, epochs=50, batch_size=64, class_weight=class_weight_dict, verbose=0)
    
    reg_tr_mask = pd.to_numeric(train_full_df["is_faulted"], errors='coerce').fillna(0).astype(int).values == 1
    X_tr_reg = X_tr[reg_tr_mask]
    y_tr_reg = pd.to_numeric(train_full_df.loc[reg_tr_mask, "location_percent"], errors='coerce').fillna(0).to_numpy(dtype=np.float32).ravel()
    
    reg = build_ann(n_components, 'regression', reg_act) 
    reg.fit(X_tr_reg, y_tr_reg, epochs=125, batch_size=64, verbose=0)
    
    return _ann_evaluate_and_report(clf, reg, scaler, pca, le, test_df, features, f"{name} (15% Held-out Test)") #Passed pca

def run_ann_network_test(train_data, test_data, features, name, clf_act, reg_act, phase_name):
    print(f"\n{'='*70}")
    print(f"{phase_name} (PCA): {name}")
    print(f"Clf Activation: {clf_act.upper()} | Reg Activation: {reg_act.upper()}")
    print(f"{'='*70}")
    
    scaler = StandardScaler()
    X_tr_raw = train_data[features].apply(pd.to_numeric, errors='coerce').fillna(0)
    X_tr_scaled = scaler.fit_transform(X_tr_raw)
    
    pca = PCA(n_components=0.95, random_state=RANDOM_STATE) # <-- Added PCA
    X_tr = np.asarray(pca.fit_transform(X_tr_scaled), dtype=np.float32)
    n_components = X_tr.shape[1]
    
    le = LabelEncoder()
    le.fit(CLASS_ORDER)
    y_tr_clf = le.transform(train_data["fault_type"])
    
    class_weights = compute_class_weight('balanced', classes=np.unique(y_tr_clf), y=y_tr_clf)
    class_weight_dict = dict(enumerate(class_weights))
    
    clf = build_ann(n_components, 'classification', clf_act) 
    clf.fit(X_tr, y_tr_clf, epochs=50, batch_size=64, class_weight=class_weight_dict, verbose=0)
    
    reg_tr_mask = pd.to_numeric(train_data["is_faulted"], errors='coerce').fillna(0).astype(int).values == 1
    X_tr_reg = X_tr[reg_tr_mask]
    y_tr_reg = pd.to_numeric(train_data.loc[reg_tr_mask, "location_percent"], errors='coerce').fillna(0).to_numpy(dtype=np.float32).ravel()
    
    reg = build_ann(n_components, 'regression', reg_act)
    reg.fit(X_tr_reg, y_tr_reg, epochs=125, batch_size=64, verbose=0)
    
    return _ann_evaluate_and_report(clf, reg, scaler, pca, le, test_data, features, f"{phase_name} - {name}") # Passed pca