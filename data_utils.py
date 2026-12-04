# data_utils.py
import pandas as pd
from sklearn.model_selection import train_test_split
from config import RANDOM_STATE, LINE_FEATURES

def load_and_split_data(path):
    df = pd.read_excel(path, keep_default_na=False)
    df["fault_type"] = df["fault_type"].astype(str)
    
    case_df = df.groupby("Case_ID", as_index=False).agg(
        case_label=("fault_type", lambda s: next((x for x in s if x != "None"), "None"))
    )
    train_cases, temp_cases = train_test_split(case_df, test_size=0.25, stratify=case_df["case_label"], random_state=RANDOM_STATE)
    val_cases, test_cases = train_test_split(temp_cases, test_size=0.60, stratify=temp_cases["case_label"], random_state=RANDOM_STATE)
    
    train_df = df[df["Case_ID"].isin(train_cases["Case_ID"])].copy()
    val_df   = df[df["Case_ID"].isin(val_cases["Case_ID"])].copy()
    test_df  = df[df["Case_ID"].isin(test_cases["Case_ID"])].copy()
    return df, train_df, val_df, test_df

def load_new_network_data(path):
    test_df = pd.read_excel(path, keep_default_na=False)
    test_df["fault_type"] = test_df["fault_type"].astype(str)
    return test_df

def get_phase_raw_features():
    feats = [f"{q}_{side}_{ph}_{m}" for q in ["V", "I"] for side in ["send", "recv"] for ph in ["a", "b", "c"] for m in ["mag", "ang"]]
    return feats + LINE_FEATURES

def get_seq_raw_features():
    feats = [f"{seq}_{prefix}_{m}" for seq in ["V0", "V1", "V2"] for prefix in ["V_send", "V_recv", "I_send", "I_recv"] for m in ["mag", "ang"]]
    return feats + LINE_FEATURES

def get_abc_delta_features():
    feats = [f"{q}_{side}_{ph}_{m}" for q in ["dV", "dI"] for side in ["send", "recv"] for ph in ["a", "b", "c"] for m in ["mag", "ang"]]
    return feats + LINE_FEATURES

def get_dseq_features():
    feats = [f"{seq}_{prefix}_{m}" for seq in ["dV0", "dV1", "dV2"] for prefix in ["V_send", "V_recv", "I_send", "I_recv"] for m in ["mag", "ang"]]
    return feats + LINE_FEATURES
