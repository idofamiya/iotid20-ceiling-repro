"""Configuration for reproducing Qaddos et al. (2024), Sci. Rep. 14:21789.

Everything the paper states is taken from the paper; everything it leaves
unspecified is marked ASSUMPTION so it can be reported honestly.
"""

# --- Features: the 51 "PSO-selected" features listed in Fig. 6 of the paper. ---
# Fig. 6 lists "Bwd_IAT_Mean" twice and never lists "Fwd_IAT_Std" (which is not
# in the dropped list of Fig. 5 either). We treat the first occurrence as a typo
# for Fwd_IAT_Std, which yields exactly 51 unique features.   ASSUMPTION
SELECTED_FEATURES = [
    "Flow_Duration", "Tot_Fwd_Pkts", "Tot_Bwd_Pkts", "TotLen_Fwd_Pkts", "TotLen_Bwd_Pkts",
    "Fwd_Pkt_Len_Max", "Fwd_Pkt_Len_Min", "Fwd_Pkt_Len_Mean", "Bwd_Pkt_Len_Max",
    "Bwd_Pkt_Len_Min", "Bwd_Pkt_Len_Mean", "Bwd_Pkt_Len_Std", "Flow_Byts/s", "Flow_Pkts/s",
    "Flow_IAT_Mean", "Flow_IAT_Std", "Flow_IAT_Max", "Flow_IAT_Min", "Fwd_IAT_Tot",
    "Fwd_IAT_Mean", "Fwd_IAT_Std", "Fwd_IAT_Max", "Fwd_IAT_Min", "Bwd_IAT_Tot",
    "Bwd_IAT_Mean", "Bwd_IAT_Max", "Bwd_IAT_Min", "Fwd_Header_Len", "Bwd_Header_Len",
    "Fwd_Pkts/s", "Bwd_Pkts/s", "Pkt_Len_Min", "Pkt_Len_Max", "Pkt_Len_Mean", "Pkt_Len_Std",
    "Pkt_Len_Var", "ACK_Flag_Cnt", "Down/Up_Ratio", "Pkt_Size_Avg", "Fwd_Seg_Size_Avg",
    "Bwd_Seg_Size_Avg", "Subflow_Fwd_Pkts", "Subflow_Fwd_Byts", "Subflow_Bwd_Pkts",
    "Subflow_Bwd_Byts", "Init_Bwd_Win_Byts", "Fwd_Act_Data_Pkts", "Idle_Mean", "Idle_Std",
    "Idle_Max", "Idle_Min",
]
assert len(SELECTED_FEATURES) == 51 and len(set(SELECTED_FEATURES)) == 51

# Fig. 5: features the paper dropped (kept here only for the sanity report).
DROPPED_FEATURES = [
    "Fwd_Pkt_Len_Std", "Bwd_IAT_Std", "Fwd_PSH_Flags", "Bwd_PSH_Flags", "Fwd_URG_Flags",
    "Bwd_URG_Flags", "FIN_Flag_Cnt", "SYN_Flag_Cnt", "RST_Flag_Cnt", "PSH_Flag_Cnt",
    "URG_Flag_Cnt", "CWE_Flag_Count", "ECE_Flag_Cnt", "Fwd_Byts/b_Avg", "Fwd_Pkts/b_Avg",
    "Fwd_Blk_Rate_Avg", "Bwd_Byts/b_Avg", "Bwd_Pkts/b_Avg", "Bwd_Blk_Rate_Avg",
    "Init_Fwd_Win_Byts", "Fwd_Seg_Size_Min", "Active_Mean", "Active_Std", "Active_Max",
    "Active_Min",
]  # the text says 34 features were dropped, but Fig. 5 names only these 25

# --- Labels (paper, "Data preprocessing" section) ---
LABEL_COLS = {"binary": "Label", "type": "Cat", "subtype": "Sub_Cat"}

# Paper Table 3 / 5 / 6 targets for the proposed CNN-GRU on IoTID20
PAPER_TARGETS = {
    "binary": dict(accuracy=99.60, f1=99.09, precision=99.17, recall=99.02),
    "type": dict(accuracy=98.15, f1=97.51, precision=97.23, recall=97.73),
    "subtype": dict(accuracy=86.76, f1=85.55, precision=87.28, recall=85.25),
}

# --- Training hyperparameters (paper Table 2 + "Hyperparameters" section) ---
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
EPOCHS = {"binary": 10, "type": 30, "subtype": 30}
DROPOUT = 0.2
OPTIMIZER = "nadam"

# --- FW-SMOTE (Maldonado et al., 2022). Paper gives no parameter values. ---
FWSMOTE_K = 5          # ASSUMPTION (SMOTE default)
FWSMOTE_P = 2          # Minkowski order; ASSUMPTION
FWSMOTE_ALPHA = 0.5    # RIM quantifier Q(r) = r**alpha; ASSUMPTION

# Where to find the IoTID20 CSV (not redistributed here; see README). First match wins.
import os as _os
DEFAULT_CSV = next((p for p in ("data/IoT Network Intrusion Dataset.csv",
                               "IoT Network Intrusion Dataset.csv",
                               "../IoT Network Intrusion Dataset.csv")
                    if _os.path.exists(p)), "data/IoT Network Intrusion Dataset.csv")
