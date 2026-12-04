# eda.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def plot_i0_i2_scatter(df, faults=["LLL", "LLLG"]):
    CLASS_COLORS = {"LLL": "tab:blue", "LLLG": "tab:red"}
    df["_I0_mag"] = np.maximum(df["V0_I_send_mag"], df["V0_I_recv_mag"])
    df["_I0_ang"] = np.where(df["V0_I_send_mag"] >= df["V0_I_recv_mag"], df["V0_I_send_ang"], df["V0_I_recv_ang"])
    df["_I2_mag"] = np.maximum(df["V2_I_send_mag"], df["V2_I_recv_mag"])
    df["_I2_ang"] = np.where(df["V2_I_send_mag"] >= df["V2_I_recv_mag"], df["V2_I_send_ang"], df["V2_I_recv_ang"])

    sub = df[df["fault_type"].isin(faults)].copy()
    ang = sub["_I0_ang"].values
    wrap_period = 2 * np.pi if (ang.min() >= -np.pi and ang.max() <= np.pi) else 360.0
    sub["_ang_plot"] = (ang + wrap_period) % wrap_period if wrap_period else ang

    fig = plt.figure(figsize=(14, 6))
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    
    for f in faults:
        s = sub[sub["fault_type"] == f]
        ax1.scatter(s["_I0_mag"], s["_I2_mag"], s=35, alpha=0.65, color=CLASS_COLORS[f], edgecolors="k", linewidths=0.3, label=f)
        ax2.scatter(s["_I0_mag"], s["_I2_mag"], s["_ang_plot"], s=30, alpha=0.65, color=CLASS_COLORS[f], edgecolors="k", linewidths=0.3)
        
    ax1.set_xlabel("I₀ mag"); ax1.set_ylabel("I₂ mag"); ax1.set_title("I₀–I₂ plane (2D)"); ax1.legend()
    ax2.set_xlabel("I₀ mag"); ax2.set_ylabel("I₂ mag"); ax2.set_zlabel("I0 angle"); ax2.set_title("I₀–I₂–I0_ang (3D)")
    plt.tight_layout(); plt.show()

def plot_phase_boxplots(df, faults=["LLL", "LLLG"]):
    df["_max_I_phase"] = df[["I_send_a_mag", "I_send_b_mag", "I_send_c_mag"]].max(axis=1)
    df["_max_V_phase"] = df[["V_send_a_mag", "V_send_b_mag", "V_send_c_mag"]].max(axis=1)
    sub = df[df["fault_type"].isin(faults)]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    sub.boxplot(column="_max_I_phase", by="fault_type", ax=ax1); ax1.set_title("Max Phase Current")
    sub.boxplot(column="_max_V_phase", by="fault_type", ax=ax2); ax2.set_title("Max Phase Voltage")
    plt.suptitle("")
    plt.tight_layout(); plt.show()
