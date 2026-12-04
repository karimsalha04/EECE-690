# config.py
import os

DATA_PATH = "/content/drive/MyDrive/EECE 690/fault_dataset.xlsx"

# Original test set 
TEST_PATH = "/content/drive/MyDrive/EECE 690/Testing_fault_dataset.xlsx" 

# New 230kV network test set
TEST_PATH_230KV = "/content/drive/MyDrive/EECE 690/Testing_fault_dataset_230kv.xlsx" 

RANDOM_STATE = 42
CLASS_ORDER = ["LG", "LL", "LLG", "LLL", "LLLG", "None"]
LINE_FEATURES = ["Length_km", "R1_pu", "X1_pu", "R0_pu", "X0_pu"]
MAX_ITER_DEFAULT = 150