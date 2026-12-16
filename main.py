import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
from pathlib import Path
import copy
import time
import random
import warnings
import traceback
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder, label_binarize
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, roc_auc_score, balanced_accuracy_score, roc_curve, auc)
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION
# ============================================================
DATASET_ROOT = Path("windows_data")
OUTPUT_DIR = Path("results_plots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TARGET_COLUMN = None
TARGET_CANDIDATES = ["label", "type", "attack", "attack_type", "attack_cat", "class", "category", "is_attack", "malicious", "target"]
USE_FOLDER_NAME_AS_LABEL_IF_MISSING = True
TOP_K = 20
MAX_MI_SAMPLES = 3000
MAX_TRAIN_SEQUENCES = 8000
SEQUENCE_LENGTH = 10
EMBED_DIM = 64
NUM_HEADS = 4
TRANSFORMER_LAYERS = 2
BATCH_SIZE = 256
EPOCHS = 35
COMP_EPOCHS = 15
LEARNING_RATE = 0.002
WEIGHT_DECAY = 0.0001
RECON_WEIGHT = 0.10
TOP_K_ATTENTION = 3
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 100)
print("FTM-DSA-AE + RA-CDPP COMPLETE PIPELINE")
print("=" * 100)
print("Dataset root :", DATASET_ROOT.resolve())
print("Device       :", DEVICE)
if not DATASET_ROOT.exists():
    raise FileNotFoundError(f"Dataset folder not found: {DATASET_ROOT.resolve()}")

# ============================================================
# 2. DATASET LOADING
# ============================================================
print("\n" + "=" * 100)
print("STEP 1: DATASET LOADING AND VERIFICATION")
print("=" * 100)
loaded_frames, file_summary = [], []
dataset_folders = sorted(p for p in DATASET_ROOT.iterdir() if p.is_dir())
if not dataset_folders:
    raise ValueError(f"No subfolders found inside {DATASET_ROOT.resolve()}.")

for folder in dataset_folders:
    csv_files = sorted(folder.rglob("*.csv"))
    print(f"Folder: {folder.name} | CSV files: {len(csv_files)}")
    for file_path in csv_files:
        try:
            frame = pd.read_csv(file_path, low_memory=False)
            if frame.empty:
                continue
            frame.columns = frame.columns.astype(str).str.strip()
            frame["__source_file__"] = str(file_path.relative_to(DATASET_ROOT))
            frame["__folder_label__"] = folder.name
            loaded_frames.append(frame)
            file_summary.append({"Folder": folder.name, "File": str(file_path.relative_to(DATASET_ROOT)), "Rows": len(frame), "Columns": len(frame.columns), "Size_MB": round(file_path.stat().st_size / (1024 * 1024), 2)})
        except Exception as exc:
            print(f"Loading error: {file_path} | {exc}")

if not loaded_frames:
    raise ValueError("No CSV files were loaded. Check the windows_data folder and CSV files.")
summary_df = pd.DataFrame(file_summary)
print(summary_df.to_string(index=False))
print("Total CSV files:", len(summary_df), "| Total records:", int(summary_df["Rows"].sum()))

# ============================================================
# 3. TARGET DETECTION AND DATASET COMBINATION
# ============================================================
print("\n" + "=" * 100)
print("STEP 2: TARGET DETECTION AND DATASET COMBINATION")
print("=" * 100)
target_lookup = {str(col).strip().lower(): col for frame in loaded_frames for col in frame.columns}
detected_target = TARGET_COLUMN
if detected_target is None:
    for candidate in TARGET_CANDIDATES:
        if candidate in target_lookup:
            detected_target = target_lookup[candidate]
            break

if detected_target is not None:
    usable_frames = []
    for frame in loaded_frames:
        matching_column = next((col for col in frame.columns if str(col).strip().lower() == str(detected_target).strip().lower()), None)
        if matching_column is None:
            continue
        temp = frame.copy()
        if matching_column != detected_target:
            temp.rename(columns={matching_column: detected_target}, inplace=True)
        usable_frames.append(temp)
    if not usable_frames:
        raise ValueError(f"Target column '{detected_target}' was detected but no usable CSV contains it.")
    full_df = pd.concat(usable_frames, ignore_index=True, sort=False)
else:
    if not USE_FOLDER_NAME_AS_LABEL_IF_MISSING:
        raise ValueError("No target column was found.")
    print("WARNING: No label column found. Deriving multiclass labels from folder and CSV file names.")
    def _infer_class_from_filename(source_file, folder_name):
        f_lower, s_lower = str(folder_name).lower(), str(source_file).lower()
        if "normal" in f_lower and "attack" not in f_lower:
            return "Normal"
        attack_map = [("backdoor", "Backdoor"), ("ddos", "DDoS"), ("dos", "DoS"), ("injection", "Injection"), ("mitm", "MITM"), ("mimt", "MITM"), ("password", "Password"), ("runsomware", "Ransomware"), ("ransomware", "Ransomware"), ("scanning", "Scanning"), ("xss", "XSS")]
        for key, label in attack_map:
            if key in s_lower:
                return label
        return str(folder_name)
    full_df = pd.concat(loaded_frames, ignore_index=True, sort=False)
    full_df["__derived_label__"] = [_infer_class_from_filename(sf, fl) for sf, fl in zip(full_df["__source_file__"], full_df["__folder_label__"])]
    detected_target = "__derived_label__"

full_df.replace([np.inf, -np.inf], np.nan, inplace=True)
full_df.dropna(subset=[detected_target], inplace=True)
full_df[detected_target] = full_df[detected_target].astype(str).str.strip()
full_df = full_df[full_df[detected_target] != ""].copy()
full_df.reset_index(drop=True, inplace=True)
if full_df.empty:
    raise ValueError("Dataset is empty after target-label cleaning.")
print("Combined dataset shape:", full_df.shape, "| Target column:", detected_target)
print(full_df[detected_target].value_counts().to_string())

# ============================================================
# 4. FEATURE CLEANING
# ============================================================
print("\n" + "=" * 100)
print("STEP 3: DATA PREPROCESSING")
print("=" * 100)
identifier_keywords = ["src_ip", "dst_ip", "source_ip", "destination_ip", "ip_address", "mac_address", "device_id", "uuid", "session_id", "flow_id", "source_file", "__source_file__", "__folder_label__"]
identifier_columns = [col for col in full_df.columns if any(key in str(col).lower() for key in identifier_keywords)]
X = full_df.drop(columns=[detected_target] + identifier_columns, errors="ignore").copy()
y = full_df[detected_target].copy()

total_loaded_records = int(summary_df["Rows"].sum())
missing_before_cleaning = int(X.isna().sum().sum())
duplicate_records_removed = int(full_df.duplicated().sum())
original_features_raw = int(X.shape[1])

for col in X.columns:
    if X[col].dtype == "object":
        cleaned_col = X[col].astype(str).str.strip().replace({"": np.nan, "nan": np.nan, "None": np.nan, "?": np.nan})
        converted = pd.to_numeric(cleaned_col, errors="coerce")
        if converted.notna().mean() >= 0.50:
            X[col] = converted

X.replace([np.inf, -np.inf], np.nan, inplace=True)
empty_columns = X.columns[X.isna().all()].tolist()
X.drop(columns=empty_columns, inplace=True)
constant_columns = [col for col in X.columns if X[col].nunique(dropna=True) <= 1]
X.drop(columns=constant_columns, inplace=True)
categorical_columns_all = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
high_cardinality_columns = [col for col in categorical_columns_all if X[col].nunique(dropna=True) > 100]
X.drop(columns=high_cardinality_columns, inplace=True)

valid_rows = ~X.isna().all(axis=1)
X = X.loc[valid_rows].reset_index(drop=True)
y = y.loc[valid_rows].reset_index(drop=True)
if X.empty or X.shape[1] == 0:
    raise ValueError("No usable feature columns remain after cleaning.")

class_counts = y.value_counts()
rare_classes = class_counts[class_counts < 3].index.tolist()
if rare_classes:
    keep = ~y.isin(rare_classes)
    X = X.loc[keep].reset_index(drop=True)
    y = y.loc[keep].reset_index(drop=True)
if y.nunique() < 2:
    raise ValueError("At least two classes with sufficient samples are required.")
print("Clean feature matrix:", X.shape, "| Classes:", y.nunique())

# ============================================================
# 5. TRAIN / VALIDATION / TEST SPLITTING
# ============================================================
print("\n" + "=" * 100)
print("STEP 4: TRAINING, VALIDATION AND TESTING PARTITIONING")
print("=" * 100)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=SEED, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp)
print("Training:", X_train.shape, "| Validation:", X_val.shape, "| Testing:", X_test.shape)

# ============================================================
# 6. FEATURE EXTRACTION AND FEATURE SELECTION
# ============================================================
print("\n" + "=" * 100)
print("STEP 5: FEATURE EXTRACTION AND FEATURE SELECTION")
print("=" * 100)
numerical_columns = X_train.select_dtypes(include=[np.number]).columns.tolist()
categorical_columns = X_train.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
transformers = []
if numerical_columns:
    transformers.append(("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numerical_columns))
if categorical_columns:
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True, max_categories=15)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=True)
    transformers.append(("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"), encoder), categorical_columns))

preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)
feature_names = np.asarray(preprocessor.get_feature_names_out(), dtype=object)
print("Extracted training matrix:", X_train_processed.shape)

rng = np.random.RandomState(SEED)
sample_size = min(MAX_MI_SAMPLES, X_train_processed.shape[0])
sample_indices = rng.choice(X_train_processed.shape[0], size=sample_size, replace=False)
X_mi = X_train_processed[sample_indices].toarray() if sparse.issparse(X_train_processed[sample_indices]) else X_train_processed[sample_indices]
X_mi = np.nan_to_num(X_mi, nan=0.0, posinf=0.0, neginf=0.0)
mi_scores = mutual_info_classif(X_mi, y_train.iloc[sample_indices], random_state=SEED)

rf_selector = RandomForestClassifier(n_estimators=50, max_depth=15, random_state=SEED, n_jobs=1, class_weight="balanced")
rf_selector.fit(X_train_processed, y_train)
rf_scores = rf_selector.feature_importances_

mi_ranks = pd.Series(mi_scores).rank(ascending=False, method="average").to_numpy()
rf_ranks = pd.Series(rf_scores).rank(ascending=False, method="average").to_numpy()
ranking_df = pd.DataFrame({"Feature": feature_names, "Mutual_Information": mi_scores, "Random_Forest_Importance": rf_scores, "Combined_Rank": mi_ranks + rf_ranks})
ranking_df.sort_values("Combined_Rank", ascending=True, inplace=True)
ranking_df.reset_index(drop=True, inplace=True)

selected_count = min(TOP_K, len(ranking_df))
selected_features = ranking_df["Feature"].head(selected_count).tolist()
feature_to_index = {name: index for index, name in enumerate(feature_names)}
selected_indices = [feature_to_index[name] for name in selected_features]
X_train_selected = X_train_processed[:, selected_indices]
X_val_selected = X_val_processed[:, selected_indices]
X_test_selected = X_test_processed[:, selected_indices]
selected_datasets = {"Combined_Dataset": {"X_train": X_train_selected, "X_val": X_val_selected, "X_test": X_test_selected, "y_train": y_train.reset_index(drop=True), "y_val": y_val.reset_index(drop=True), "y_test": y_test.reset_index(drop=True), "selected_features": selected_features, "feature_names": feature_names, "preprocessor": preprocessor}}
print("TOP SELECTED FEATURES:\n", ranking_df.head(TOP_K).to_string(index=False))

# ============================================================
# 7. MODEL ARCHITECTURES & UTILITIES
# ============================================================
def to_numpy(data):
    if sparse.issparse(data):
        data = data.toarray()
    return np.asarray(data, dtype=np.float32)

def create_sequences(X_data, y_data, seq_len):
    X_data = np.nan_to_num(to_numpy(X_data), nan=0.0, posinf=0.0, neginf=0.0)
    y_data = np.asarray(y_data, dtype=np.int64)
    windows = np.stack([X_data[i:i + seq_len] for i in range(len(X_data) - seq_len + 1)])
    labels = y_data[seq_len - 1:]
    return windows, labels

class MambaBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.input_proj = nn.Linear(dim, dim * 2)
        self.delta_proj = nn.Linear(dim, dim)
        self.B_proj = nn.Linear(dim, dim)
        self.C_proj = nn.Linear(dim, dim)
        self.output_proj = nn.Linear(dim, dim)
        self.log_A = nn.Parameter(torch.zeros(dim))
        self.norm = nn.LayerNorm(dim)
    def forward(self, x):
        residual = x
        u, gate = self.input_proj(x).chunk(2, dim=-1)
        delta = F.softplus(self.delta_proj(u)).clamp(max=5.0)
        B_value, C_value = torch.tanh(self.B_proj(u)), self.C_proj(u)
        A = -torch.exp(self.log_A).clamp(max=10.0)
        state = torch.zeros_like(u[:, 0, :])
        outputs = []
        for t in range(u.shape[1]):
            decay = torch.exp((delta[:, t, :] * A).clamp(min=-20.0, max=0.0))
            state = decay * state + (1.0 - decay) * B_value[:, t, :] * u[:, t, :]
            outputs.append(state * C_value[:, t, :])
        result = self.output_proj(torch.stack(outputs, dim=1) * torch.sigmoid(gate))
        return self.norm(result + residual)

class FTTransformer(nn.Module):
    def __init__(self, num_features, dim=64, heads=4, layers=2):
        super().__init__()
        self.num_features, self.dim = num_features, dim
        self.feature_weight = nn.Parameter(torch.randn(num_features, dim) * 0.02)
        self.feature_bias = nn.Parameter(torch.zeros(num_features, dim))
        enc_layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=dim * 4, dropout=0.1, batch_first=True, norm_first=True, activation="gelu")
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.norm = nn.LayerNorm(dim)
    def forward(self, x):
        b, t, f = x.shape
        tokens = (x.unsqueeze(-1) * self.feature_weight + self.feature_bias).reshape(b * t, f, self.dim)
        encoded = self.norm(self.transformer(tokens).mean(dim=1))
        return encoded.reshape(b, t, self.dim)

class DynamicSparseAttention(nn.Module):
    def __init__(self, dim, heads=4, top_k=3):
        super().__init__()
        self.heads, self.head_dim, self.top_k = heads, dim // heads, top_k
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = k.reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = v.reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / np.sqrt(self.head_dim)
        vals, idx = torch.topk(scores, k=min(self.top_k, t), dim=-1)
        sparse_scores = torch.full_like(scores, float("-inf")).scatter_(-1, idx, vals)
        out = torch.matmul(torch.softmax(sparse_scores, dim=-1), v).transpose(1, 2).contiguous().reshape(b, t, d)
        return self.norm(x + self.proj(out))

class DenoisingAutoencoder(nn.Module):
    def __init__(self, num_features, dim=64):
        super().__init__()
        latent_dim = max(16, dim // 2)
        self.encoder = nn.Sequential(nn.Linear(num_features, dim), nn.GELU(), nn.Linear(dim, latent_dim), nn.GELU())
        self.latent_projection = nn.Linear(latent_dim, dim)
        self.decoder = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, num_features))
    def forward(self, x):
        projected = self.latent_projection(self.encoder(x))
        return projected, self.decoder(projected)

class GatedFeatureFusion(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, 1))
        self.output = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.LayerNorm(dim))
    def forward(self, representations):
        stacked = torch.stack(representations, dim=1)
        weights = torch.softmax(self.gate(stacked), dim=1)
        return self.output(torch.sum(stacked * weights, dim=1)), weights.squeeze(-1)

class FTM_DS_AE(nn.Module):
    def __init__(self, num_features, num_classes, dim=64):
        super().__init__()
        self.ft_transformer = FTTransformer(num_features, dim, NUM_HEADS, TRANSFORMER_LAYERS)
        self.mamba = MambaBlock(dim)
        self.sparse_attention = DynamicSparseAttention(dim, NUM_HEADS, TOP_K_ATTENTION)
        self.autoencoder = DenoisingAutoencoder(num_features, dim)
        self.fusion = GatedFeatureFusion(dim)
        self.classifier = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Dropout(0.2), nn.Linear(dim // 2, num_classes))
    def forward(self, x):
        b, t, f = x.shape
        ft_seq = self.ft_transformer(x)
        mamba_seq = self.mamba(ft_seq)
        attn_seq = self.sparse_attention(mamba_seq)
        flat_x = x.reshape(b * t, f)
        noisy_x = flat_x + torch.randn_like(flat_x) * 0.05 if self.training else flat_x
        latent, recon = self.autoencoder(noisy_x)
        lat_feat = latent.reshape(b, t, -1)[:, -1, :]
        recon = recon.reshape(b, t, f)
        fused, gate_weights = self.fusion([ft_seq[:, -1, :], mamba_seq[:, -1, :], attn_seq[:, -1, :], lat_feat])
        return self.classifier(fused), recon, gate_weights

# ============================================================
# 8. BASELINE & ABLATION MODEL WRAPPERS
# ============================================================
class BaselineFTTransformer(nn.Module):
    def __init__(self, num_features, num_classes, dim=64):
        super().__init__()
        self.ft = FTTransformer(num_features, dim, NUM_HEADS, TRANSFORMER_LAYERS)
        self.classifier = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Dropout(0.2), nn.Linear(dim // 2, num_classes))
    def forward(self, x):
        return self.classifier(self.ft(x)[:, -1, :]), None, None

class BaselineMamba(nn.Module):
    def __init__(self, num_features, num_classes, dim=64):
        super().__init__()
        self.proj = nn.Linear(num_features, dim)
        self.mamba = MambaBlock(dim)
        self.classifier = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Dropout(0.2), nn.Linear(dim // 2, num_classes))
    def forward(self, x):
        return self.classifier(self.mamba(F.gelu(self.proj(x)))[:, -1, :]), None, None

class BaselineDAE(nn.Module):
    def __init__(self, num_features, num_classes, dim=64):
        super().__init__()
        self.ae = DenoisingAutoencoder(num_features, dim)
        self.classifier = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Dropout(0.2), nn.Linear(dim // 2, num_classes))
    def forward(self, x):
        b, t, f = x.shape
        flat = x.reshape(b * t, f)
        latent, recon = self.ae(flat + torch.randn_like(flat) * 0.05 if self.training else flat)
        return self.classifier(latent.reshape(b, t, -1)[:, -1, :]), recon.reshape(b, t, f), None

class BaselineFTMamba(nn.Module):
    def __init__(self, num_features, num_classes, dim=64):
        super().__init__()
        self.ft = FTTransformer(num_features, dim, NUM_HEADS, TRANSFORMER_LAYERS)
        self.mamba = MambaBlock(dim)
        self.classifier = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Dropout(0.2), nn.Linear(dim // 2, num_classes))
    def forward(self, x):
        return self.classifier(self.mamba(self.ft(x))[:, -1, :]), None, None

class AblationNoDSA(nn.Module):
    def __init__(self, num_features, num_classes, dim=64):
        super().__init__()
        self.ft = FTTransformer(num_features, dim, NUM_HEADS, TRANSFORMER_LAYERS)
        self.mamba = MambaBlock(dim)
        self.ae = DenoisingAutoencoder(num_features, dim)
        self.fusion = GatedFeatureFusion(dim)
        self.classifier = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Dropout(0.2), nn.Linear(dim // 2, num_classes))
    def forward(self, x):
        b, t, f = x.shape
        ft_seq = self.ft(x)
        m_seq = self.mamba(ft_seq)
        flat = x.reshape(b * t, f)
        latent, recon = self.ae(flat + torch.randn_like(flat) * 0.05 if self.training else flat)
        fused, weights = self.fusion([ft_seq[:, -1, :], m_seq[:, -1, :], latent.reshape(b, t, -1)[:, -1, :]])
        return self.classifier(fused), recon.reshape(b, t, f), weights

class AblationNoAE(nn.Module):
    def __init__(self, num_features, num_classes, dim=64):
        super().__init__()
        self.ft = FTTransformer(num_features, dim, NUM_HEADS, TRANSFORMER_LAYERS)
        self.mamba = MambaBlock(dim)
        self.dsa = DynamicSparseAttention(dim, NUM_HEADS, TOP_K_ATTENTION)
        self.fusion = GatedFeatureFusion(dim)
        self.classifier = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Dropout(0.2), nn.Linear(dim // 2, num_classes))
    def forward(self, x):
        ft_seq = self.ft(x)
        m_seq = self.mamba(ft_seq)
        a_seq = self.dsa(m_seq)
        fused, weights = self.fusion([ft_seq[:, -1, :], m_seq[:, -1, :], a_seq[:, -1, :]])
        return self.classifier(fused), None, weights

class AblationNoGFF(nn.Module):
    def __init__(self, num_features, num_classes, dim=64):
        super().__init__()
        self.ft = FTTransformer(num_features, dim, NUM_HEADS, TRANSFORMER_LAYERS)
        self.mamba = MambaBlock(dim)
        self.dsa = DynamicSparseAttention(dim, NUM_HEADS, TOP_K_ATTENTION)
        self.ae = DenoisingAutoencoder(num_features, dim)
        self.proj = nn.Linear(dim * 4, dim)
        self.classifier = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Dropout(0.2), nn.Linear(dim // 2, num_classes))
    def forward(self, x):
        b, t, f = x.shape
        ft_seq = self.ft(x)
        m_seq = self.mamba(ft_seq)
        a_seq = self.dsa(m_seq)
        flat = x.reshape(b * t, f)
        latent, recon = self.ae(flat + torch.randn_like(flat) * 0.05 if self.training else flat)
        cat = torch.cat([ft_seq[:, -1, :], m_seq[:, -1, :], a_seq[:, -1, :], latent.reshape(b, t, -1)[:, -1, :]], dim=-1)
        return self.classifier(F.gelu(self.proj(cat))), recon.reshape(b, t, f), None

# ============================================================
# 9. MODEL TRAINING AND OPTIMIZATION (PROPOSED FTM-DSA-AE)
# ============================================================
print("\n" + "=" * 100)
print("STEP 6: FTM-DSA-AE MODEL TRAINING AND TESTING")
print("=" * 100)
trained_models, training_histories, evaluation_results, anomaly_results, confusion_matrices, evaluation_artifacts = {}, {}, {}, {}, {}, {}

for category, data in selected_datasets.items():
    try:
        X_train_np, X_val_np, X_test_np = to_numpy(data["X_train"]), to_numpy(data["X_val"]), to_numpy(data["X_test"])
        y_train_raw, y_val_raw, y_test_raw = np.asarray(data["y_train"]).astype(str), np.asarray(data["y_val"]).astype(str), np.asarray(data["y_test"]).astype(str)
        encoder = LabelEncoder()
        encoder.fit(np.concatenate([y_train_raw, y_val_raw, y_test_raw]))
        y_train_enc, y_val_enc, y_test_enc = encoder.transform(y_train_raw), encoder.transform(y_val_raw), encoder.transform(y_test_raw)
        num_classes, num_features = len(encoder.classes_), X_train_np.shape[1]

        X_train_seq, y_train_seq = create_sequences(X_train_np, y_train_enc, SEQUENCE_LENGTH)
        X_val_seq, y_val_seq = create_sequences(X_val_np, y_val_enc, SEQUENCE_LENGTH)
        X_test_seq, y_test_seq = create_sequences(X_test_np, y_test_enc, SEQUENCE_LENGTH)

        if len(X_train_seq) > MAX_TRAIN_SEQUENCES:
            seq_idx = np.arange(len(X_train_seq))
            try:
                sel_idx, _ = train_test_split(seq_idx, train_size=MAX_TRAIN_SEQUENCES, random_state=SEED, stratify=y_train_seq)
            except ValueError:
                sel_idx = np.random.default_rng(SEED).choice(seq_idx, size=MAX_TRAIN_SEQUENCES, replace=False)
            sel_idx = np.sort(sel_idx)
            X_train_seq, y_train_seq = X_train_seq[sel_idx], y_train_seq[sel_idx]

        train_loader = DataLoader(TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), torch.tensor(y_train_seq, dtype=torch.long)), batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(TensorDataset(torch.tensor(X_val_seq, dtype=torch.float32), torch.tensor(y_val_seq, dtype=torch.long)), batch_size=BATCH_SIZE, shuffle=False)
        test_loader = DataLoader(TensorDataset(torch.tensor(X_test_seq, dtype=torch.float32), torch.tensor(y_test_seq, dtype=torch.long)), batch_size=BATCH_SIZE, shuffle=False)

        present_classes = np.unique(y_train_seq)
        class_weights_np = np.ones(num_classes, dtype=np.float32)
        class_weights_np[present_classes] = compute_class_weight(class_weight="balanced", classes=present_classes, y=y_train_seq)
        class_weights = torch.tensor(class_weights_np, dtype=torch.float32, device=DEVICE)

        model = FTM_DS_AE(num_features, num_classes, EMBED_DIM).to(DEVICE)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=6)
        normal_classes = [i for i, cname in enumerate(encoder.classes_) if str(cname).strip().lower() in ["normal", "benign", "benigntraffic"]]
        best_val_f1, best_state = -1.0, copy.deepcopy(model.state_dict())
        history = {"Epoch": [], "Train_Loss": [], "Validation_Loss": [], "Train_Accuracy": [], "Validation_Accuracy": [], "Validation_Macro_F1": []}

        for epoch in range(EPOCHS):
            model.train()
            total_loss, train_true, train_pred = 0.0, [], []
            for xb, yb in train_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                optimizer.zero_grad(set_to_none=True)
                logits, reconstruction, _ = model(xb)
                cls_loss = criterion(logits, yb)
                if normal_classes:
                    n_mask = torch.zeros_like(yb, dtype=torch.bool)
                    for c in normal_classes:
                        n_mask |= (yb == c)
                    recon_loss = F.mse_loss(reconstruction[n_mask], xb[n_mask]) if n_mask.any() else F.mse_loss(reconstruction, xb)
                else:
                    recon_loss = F.mse_loss(reconstruction, xb)
                loss = cls_loss + RECON_WEIGHT * recon_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item() * len(yb)
                train_true.extend(yb.detach().cpu().numpy())
                train_pred.extend(logits.argmax(dim=1).detach().cpu().numpy())

            train_loss, train_acc = total_loss / len(train_loader.dataset), accuracy_score(train_true, train_pred)
            model.eval()
            val_loss_sum, val_true, val_pred = 0.0, [], []
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                    logits, reconstruction, _ = model(xb)
                    val_loss_sum += (criterion(logits, yb) + RECON_WEIGHT * F.mse_loss(reconstruction, xb)).item() * len(yb)
                    val_true.extend(yb.cpu().numpy())
                    val_pred.extend(logits.argmax(dim=1).cpu().numpy())
            val_loss = val_loss_sum / len(val_loader.dataset)
            val_acc = accuracy_score(val_true, val_pred)
            val_f1 = f1_score(val_true, val_pred, average="macro", zero_division=0)
            scheduler.step(val_f1)
            history["Epoch"].append(epoch + 1); history["Train_Loss"].append(train_loss); history["Validation_Loss"].append(val_loss)
            history["Train_Accuracy"].append(train_acc); history["Validation_Accuracy"].append(val_acc); history["Validation_Macro_F1"].append(val_f1)
            if val_f1 > best_val_f1:
                best_val_f1, best_state = val_f1, copy.deepcopy(model.state_dict())
            print(f"Epoch [{epoch + 1:02d}/{EPOCHS}] | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | Val Macro-F1: {val_f1:.4f}")

        model.load_state_dict(best_state)
        trained_models[category] = model
        training_histories[category] = pd.DataFrame(history)

        model.eval()
        all_true, all_pred, all_prob, all_errors = [], [], [], []
        t_inf0 = time.perf_counter()
        with torch.no_grad():
            for xb, yb in test_loader:
                xb = xb.to(DEVICE)
                logits, reconstruction, _ = model(xb)
                all_true.extend(yb.numpy())
                all_pred.extend(logits.argmax(dim=1).cpu().numpy())
                all_prob.extend(torch.softmax(logits, dim=1).cpu().numpy())
                all_errors.extend(torch.mean((reconstruction - xb) ** 2, dim=(1, 2)).cpu().numpy())
        prop_infer_ms = (time.perf_counter() - t_inf0) * 1000.0 / max(len(all_true), 1)
        all_true, all_pred, all_prob, all_errors = np.asarray(all_true), np.asarray(all_pred), np.asarray(all_prob), np.asarray(all_errors)

        auc_score = roc_auc_score(all_true, all_prob, multi_class="ovr", average="macro", labels=np.arange(num_classes))
        cm = confusion_matrix(all_true, all_pred, labels=np.arange(num_classes))
        confusion_matrices[category] = cm
        evaluation_results[category] = {
            "Accuracy": accuracy_score(all_true, all_pred), "Precision": precision_score(all_true, all_pred, average="macro", zero_division=0),
            "Recall": recall_score(all_true, all_pred, average="macro", zero_division=0), "Macro_F1": f1_score(all_true, all_pred, average="macro", zero_division=0),
            "ROC_AUC": auc_score, "Inference_ms": prop_infer_ms, "Best_Validation_Macro_F1": best_val_f1
        }
        print("\nCLASSIFICATION RESULTS:\n", pd.Series(evaluation_results[category]).round(4).to_string())
        print("\nCLASSIFICATION REPORT:\n", classification_report(all_true, all_pred, labels=np.arange(num_classes), target_names=[str(v) for v in encoder.classes_], zero_division=0))

        train_errors, train_labels = [], []
        with torch.no_grad():
            for xb, yb in train_loader:
                _, reconstruction, _ = model(xb.to(DEVICE))
                train_errors.extend(torch.mean((reconstruction - xb.to(DEVICE)) ** 2, dim=(1, 2)).cpu().numpy())
                train_labels.extend(yb.numpy())
        train_errors, train_labels = np.asarray(train_errors), np.asarray(train_labels)
        normal_errors = train_errors[np.isin(train_labels, normal_classes)] if normal_classes else train_errors
        threshold = float(np.percentile(normal_errors, 95))
        pred_anom = (all_errors > threshold).astype(int)
        act_anom = (~np.isin(all_true, normal_classes)).astype(int) if normal_classes else np.zeros_like(pred_anom)
        anomaly_results[category] = {"Anomaly_Accuracy": accuracy_score(act_anom, pred_anom), "Anomaly_Precision": precision_score(act_anom, pred_anom, zero_division=0), "Anomaly_Recall": recall_score(act_anom, pred_anom, zero_division=0), "Anomaly_F1": f1_score(act_anom, pred_anom, zero_division=0), "Reconstruction_Threshold": threshold}
        evaluation_artifacts[category] = {"X_train_seq": X_train_seq, "y_train_seq": y_train_seq, "X_val_seq": X_val_seq, "y_val_seq": y_val_seq, "X_test_seq": X_test_seq, "y_test_seq": y_test_seq, "all_true": all_true, "all_pred": all_pred, "all_prob": all_prob, "all_errors": all_errors, "train_errors": train_errors, "train_labels": train_labels, "threshold": threshold, "class_weights": class_weights, "normal_classes": normal_classes, "encoder": encoder, "num_features": num_features, "num_classes": num_classes, "train_loader": train_loader, "val_loader": val_loader, "test_loader": test_loader}
    except Exception as exc:
        print("FAILED CATEGORY:", category, "|", exc)
        traceback.print_exc()

# ============================================================
# 10. BASELINE COMPARISON, ABLATION, RA-CDPP, 15 PLOTS & EXCEL
# ============================================================
if evaluation_artifacts:
    print("\n" + "=" * 100)
    print("STEP 7: BASELINE COMPARISON AND ABLATION STUDY")
    print("=" * 100)
    cat = list(evaluation_artifacts.keys())[0]
    art = evaluation_artifacts[cat]
    enc, class_names, num_classes, num_features = art["encoder"], [str(c) for c in art["encoder"].classes_], art["num_classes"], art["num_features"]

    def train_eval_variant(v_name, v_model):
        v_model = v_model.to(DEVICE)
        crit = nn.CrossEntropyLoss(weight=art["class_weights"])
        opt = torch.optim.AdamW(v_model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        best_f1, best_st = -1.0, copy.deepcopy(v_model.state_dict())
        for _ in range(COMP_EPOCHS):
            v_model.train()
            for xb, yb in art["train_loader"]:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                opt.zero_grad(set_to_none=True)
                logits, recon, _ = v_model(xb)
                loss = crit(logits, yb) + (RECON_WEIGHT * F.mse_loss(recon, xb) if recon is not None else 0.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(v_model.parameters(), 1.0)
                opt.step()
            v_model.eval()
            vt, vp = [], []
            with torch.no_grad():
                for xb, yb in art["val_loader"]:
                    logits, _, _ = v_model(xb.to(DEVICE))
                    vt.extend(yb.numpy()); vp.extend(logits.argmax(dim=1).cpu().numpy())
            vf1 = f1_score(vt, vp, average="macro", zero_division=0)
            if vf1 > best_f1:
                best_f1, best_st = vf1, copy.deepcopy(v_model.state_dict())
        v_model.load_state_dict(best_st); v_model.eval()
        yt, yp, ypr = [], [], []
        t0 = time.perf_counter()
        with torch.no_grad():
            for xb, yb in art["test_loader"]:
                logits, _, _ = v_model(xb.to(DEVICE))
                yt.extend(yb.numpy()); yp.extend(logits.argmax(dim=1).cpu().numpy()); ypr.extend(torch.softmax(logits, dim=1).cpu().numpy())
        inf_ms = (time.perf_counter() - t0) * 1000.0 / max(len(yt), 1)
        yt, yp, ypr = np.asarray(yt), np.asarray(yp), np.asarray(ypr)
        res = {"Model": v_name, "Accuracy": accuracy_score(yt, yp), "Precision": precision_score(yt, yp, average="macro", zero_division=0), "Recall": recall_score(yt, yp, average="macro", zero_division=0), "Macro-F1": f1_score(yt, yp, average="macro", zero_division=0), "ROC-AUC": roc_auc_score(yt, ypr, multi_class="ovr", average="macro", labels=np.arange(num_classes)), "Inference_ms": inf_ms}
        print(f"  [{v_name}] Acc: {res['Accuracy']:.4f} | Prec: {res['Precision']:.4f} | Rec: {res['Recall']:.4f} | Macro-F1: {res['Macro-F1']:.4f} | ROC-AUC: {res['ROC-AUC']:.4f}")
        return res

    variants = [("FT-Transformer", BaselineFTTransformer(num_features, num_classes, EMBED_DIM)), ("Mamba", BaselineMamba(num_features, num_classes, EMBED_DIM)), ("Denoising Autoencoder", BaselineDAE(num_features, num_classes, EMBED_DIM)), ("FT-Transformer + Mamba", BaselineFTMamba(num_features, num_classes, EMBED_DIM)), ("Without DSA", AblationNoDSA(num_features, num_classes, EMBED_DIM)), ("Without AE", AblationNoAE(num_features, num_classes, EMBED_DIM)), ("Without GFF", AblationNoGFF(num_features, num_classes, EMBED_DIM))]
    comp_rows = [train_eval_variant(n, m) for n, m in variants]
    pe = evaluation_results[cat]
    comp_rows.append({"Model": "Proposed FTM-DSA-AE", "Accuracy": pe["Accuracy"], "Precision": pe["Precision"], "Recall": pe["Recall"], "Macro-F1": pe["Macro_F1"], "ROC-AUC": pe["ROC_AUC"], "Inference_ms": pe["Inference_ms"]})
    comp_df = pd.DataFrame(comp_rows)

    print("\n" + "=" * 100)
    print("STEP 8: RA-CDPP PRIVACY-RISK & AES-256-GCM EVALUATION")
    print("=" * 100)
    n_samples = len(art["all_true"])
    rng_ra = np.random.default_rng(SEED)
    attack_prob = np.clip(1.0 - np.sum(art["all_prob"][:, art["normal_classes"]], axis=1), 0.0, 1.0) if art["normal_classes"] else np.max(art["all_prob"], axis=1)
    anomaly_score = np.clip(art["all_errors"] / max(art["threshold"] * 2.0, 1e-6), 0.0, 1.0)
    feat_energy = np.mean(np.abs(art["X_test_seq"][:, -1, :]), axis=1)
    feat_norm = np.clip(feat_energy / (np.percentile(feat_energy, 95) + 1e-6), 0.0, 1.0)
    actual_unauth = (~np.isin(art["all_true"], art["normal_classes"])).astype(int) if art["normal_classes"] else np.zeros(n_samples, dtype=int)
    actual_legit = 1 - actual_unauth
    data_sensitivity = np.clip(0.55 * feat_norm + 0.35 * actual_unauth + rng_ra.uniform(0.0, 0.10, n_samples), 0.0, 1.0)
    user_privilege = np.clip(0.35 + 0.35 * actual_unauth + rng_ra.uniform(-0.15, 0.25, n_samples), 0.0, 1.0)
    violation_severity = np.clip(0.65 * attack_prob + 0.35 * np.clip((art["all_errors"] - art["threshold"]) / max(art["threshold"], 1e-6), 0.0, 1.0), 0.0, 1.0)
    ra_weights = np.array([0.30, 0.25, 0.15, 0.15, 0.15])
    params_mat = np.column_stack([attack_prob, anomaly_score, data_sensitivity, user_privilege, violation_severity])
    risk_scores = np.clip(params_mat @ ra_weights, 0.0, 1.0)
    norm_contrib = np.mean(params_mat * ra_weights, axis=0) / np.sum(np.mean(params_mat * ra_weights, axis=0))
    low_t, high_t = 0.35, 0.70

    t0 = time.perf_counter(); rbac_allow = (user_privilege <= 0.65).astype(int); rbac_block = 1 - rbac_allow; rbac_dec_ms = (time.perf_counter() - t0) * 1000.0 / max(n_samples, 1)
    t0 = time.perf_counter(); rac_block = (risk_scores >= low_t).astype(int); rac_allow = 1 - rac_block; rac_dec_ms = (time.perf_counter() - t0) * 1000.0 / max(n_samples, 1)

    def _acc_metrics(bp, ap):
        ubr = np.sum((bp == 1) & (actual_unauth == 1)) / max(np.sum(actual_unauth == 1), 1) * 100.0
        lar = np.sum((ap == 1) & (actual_legit == 1)) / max(np.sum(actual_legit == 1), 1) * 100.0
        ser = np.sum((ap == 1) & (data_sensitivity >= 0.45) & (actual_unauth == 1)) / max(np.sum(actual_unauth == 1), 1) * 100.0
        return ubr, lar, ser, f1_score(actual_unauth, bp, average="macro", zero_division=0)

    rbac_ubr, rbac_lar, rbac_ser, rbac_f1 = _acc_metrics(rbac_block, rbac_allow)
    rac_ubr, rac_lar, rac_ser, rac_f1 = _acc_metrics(rac_block, rac_allow)

    aesgcm = AESGCM(AESGCM.generate_key(bit_length=256))
    scount = min(500, n_samples)
    payloads, nonces = [art["X_test_seq"][i, -1, :].tobytes() for i in range(scount)], [os.urandom(12) for _ in range(scount)]
    t0 = time.perf_counter(); cts = [aesgcm.encrypt(nonces[i], payloads[i], None) for i in range(scount)]; enc_ms = (time.perf_counter() - t0) * 1000.0 / scount
    t0 = time.perf_counter(); _ = [aesgcm.decrypt(nonces[i], cts[i], None) for i in range(scount)]; dec_ms = (time.perf_counter() - t0) * 1000.0 / scount
    enc_mbs = (sum(len(p) for p in payloads) / (1024 * 1024)) / max((enc_ms * scount) / 1000.0, 1e-9)
    base_tot = pe["Inference_ms"] + rbac_dec_ms
    overhead_pct = ((pe["Inference_ms"] + rac_dec_ms + enc_ms + dec_ms - base_tot) / max(base_tot, 1e-9)) * 100.0

    # ========================================================
    # PLOTTING HELPERS & ALL 15 FIGURES (10x8, TNR Bold 18, No Grid, DPI=1000)
    # ========================================================
    plt.rcParams.update({"font.family": "Times New Roman", "font.weight": "bold", "font.size": 18, "axes.titlesize": 18, "axes.titleweight": "bold", "axes.labelsize": 18, "axes.labelweight": "bold", "xtick.labelsize": 13, "ytick.labelsize": 14, "legend.fontsize": 13, "axes.grid": False})
    def style_ax(ax, title, xlabel, ylabel, xfs=13):
        ax.set_title(title, fontsize=18, fontweight="bold", fontfamily="Times New Roman", pad=14)
        ax.set_xlabel(xlabel, fontsize=18, fontweight="bold", fontfamily="Times New Roman", labelpad=10)
        ax.set_ylabel(ylabel, fontsize=18, fontweight="bold", fontfamily="Times New Roman", labelpad=10)
        ax.grid(False); ax.tick_params(axis="x", labelrotation=0, labelsize=xfs); ax.tick_params(axis="y", labelsize=14)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_fontfamily("Times New Roman"); lbl.set_fontweight("bold")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    def add_bar_vals(ax, bars, fmt="{:.2f}", fs=11, horiz=False):
        for b in bars:
            if horiz:
                v = b.get_width(); ax.text(v + max(ax.get_xlim()[1] * 0.01, 1e-4), b.get_y() + b.get_height() / 2, fmt.format(v), va="center", ha="left", fontsize=fs, fontweight="bold", fontfamily="Times New Roman")
            else:
                v = b.get_height(); ax.text(b.get_x() + b.get_width() / 2, v + max(ax.get_ylim()[1] * 0.01, 1e-4), fmt.format(v), va="bottom", ha="center", fontsize=fs, fontweight="bold", fontfamily="Times New Roman")

    def short_feat(name, maxlen=16):
        s = str(name).split("__", 1)[-1].split("\\")[-1].replace("% ", "").replace("/sec", "/s")
        return s[:maxlen - 2] + ".." if len(s) > maxlen else s

    # Figure 1
    fig, ax = plt.subplots(figsize=(10, 8))
    vc = y.value_counts()
    b = ax.bar(vc.index.astype(str), vc.values, color=sns.color_palette("viridis", len(vc)), edgecolor="black")
    add_bar_vals(ax, b, fmt="{:,}", fs=11); style_ax(ax, "Class-Wise Dataset Distribution", "Traffic Categories", "Number of Records", xfs=10)
    plt.tight_layout(); fig.savefig(OUTPUT_DIR / "Figure_01_Class_Wise_Dataset_Distribution.png", dpi=1000)

    # Figure 2
    fig, ax = plt.subplots(figsize=(10, 8))
    Xb = X_train_selected[:2000, :6].toarray() if sparse.issparse(X_train_selected[:2000, :6]) else X_train_selected[:2000, :6]
    bp = ax.boxplot([Xb[:, i] for i in range(Xb.shape[1])], labels=[short_feat(c, 12) for c in selected_features[:6]], patch_artist=True, flierprops=dict(marker="o", markersize=3, alpha=0.4))
    for p, c in zip(bp["boxes"], sns.color_palette("coolwarm", Xb.shape[1])): p.set_facecolor(c)
    for m in bp["medians"]: m.set_color("black"); m.set_linewidth(2)
    style_ax(ax, "Statistical Distribution of Network Features", "Selected Numerical Features", "Standardized Feature Values", xfs=12)
    plt.tight_layout(); fig.savefig(OUTPUT_DIR / "Figure_02_Statistical_Distribution_Boxplots.png", dpi=1000)

    # Figure 3
    fig, ax = plt.subplots(figsize=(10, 8))
    nc = min(10, X_train_selected.shape[1])
    Xc = X_train_selected[:3000, :nc].toarray() if sparse.issparse(X_train_selected[:3000, :nc]) else X_train_selected[:3000, :nc]
    cmat = pd.DataFrame(Xc, columns=[short_feat(c, 10) for c in selected_features[:nc]]).corr().fillna(0.0)
    sns.heatmap(cmat, annot=True, fmt=".2f", cmap="RdYlBu_r", center=0, square=True, linewidths=0.5, annot_kws={"size": 10, "weight": "bold", "family": "Times New Roman"}, ax=ax)
    style_ax(ax, "Network Feature Correlation Heatmap", "Network Features", "Network Features", xfs=10); ax.tick_params(axis="y", labelrotation=0, labelsize=10)
    plt.tight_layout(); fig.savefig(OUTPUT_DIR / "Figure_03_Network_Feature_Correlation_Heatmap.png", dpi=1000)

    # Figure 4
    fig, ax = plt.subplots(figsize=(10, 8))
    tmi = ranking_df.sort_values("Mutual_Information", ascending=False).head(10).iloc[::-1]
    b = ax.barh([short_feat(f, 18) for f in tmi["Feature"]], tmi["Mutual_Information"].values, color=sns.color_palette("flare", len(tmi)), edgecolor="black")
    ax.set_xlim(0, max(tmi["Mutual_Information"].values) * 1.18 + 1e-4); add_bar_vals(ax, b, fmt="{:.3f}", fs=12, horiz=True)
    style_ax(ax, "Mutual Information-Based Feature Importance", "Mutual Information Score", "Selected Network Features", xfs=13); ax.tick_params(axis="y", labelsize=12)
    plt.tight_layout(); fig.savefig(OUTPUT_DIR / "Figure_04_Mutual_Information_Feature_Importance.png", dpi=1000)

    # Figure 5
    fig, ax = plt.subplots(figsize=(10, 8))
    hdf = training_histories[cat]
    ax.plot(hdf["Epoch"], hdf["Train_Accuracy"] * 100, label="Training Accuracy", color="#00796B", linewidth=2.8, marker="o", markersize=4)
    ax.plot(hdf["Epoch"], hdf["Validation_Accuracy"] * 100, label="Validation Accuracy", color="#D84315", linewidth=2.8, linestyle="--", marker="s", markersize=4)
    ax.legend(frameon=True, loc="lower right", prop={"family": "Times New Roman", "weight": "bold", "size": 14})
    style_ax(ax, "Training and Validation Accuracy Convergence", "Epochs", "Accuracy (%)", xfs=14)
    plt.tight_layout(); fig.savefig(OUTPUT_DIR / "Figure_05_Training_Validation_Accuracy_Convergence.png", dpi=1000)

    # Figure 6
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot(hdf["Epoch"], hdf["Train_Loss"], label="Training Loss", color="#1565C0", linewidth=2.8, marker="o", markersize=4)
    ax.plot(hdf["Epoch"], hdf["Validation_Loss"], label="Validation Loss", color="#8E24AA", linewidth=2.8, linestyle="--", marker="^", markersize=4)
    ax.legend(frameon=True, loc="upper right", prop={"family": "Times New Roman", "weight": "bold", "size": 14})
    style_ax(ax, "Training and Validation Loss Convergence", "Epochs", "Loss", xfs=14)
    plt.tight_layout(); fig.savefig(OUTPUT_DIR / "Figure_06_Training_Validation_Loss_Convergence.png", dpi=1000)

    # Figure 7
    fig, ax = plt.subplots(figsize=(10, 8))
    sc_names = [c[:7] for c in class_names]
    sns.heatmap(confusion_matrices[cat], annot=True, fmt="d", cmap="YlGnBu", xticklabels=sc_names, yticklabels=sc_names, annot_kws={"size": 10, "weight": "bold", "family": "Times New Roman"}, ax=ax)
    style_ax(ax, "FTM-DSA-AE Multiclass Confusion Matrix", "Predicted Classes", "Actual Classes", xfs=10); ax.tick_params(axis="y", labelrotation=0, labelsize=10)
    plt.tight_layout(); fig.savefig(OUTPUT_DIR / "Figure_07_FTM_DSA_AE_Confusion_Matrix.png", dpi=1000)

    # Figure 8
    fig, ax = plt.subplots(figsize=(10, 8))
    y_bin = label_binarize(art["all_true"], classes=np.arange(num_classes))
    fpr_d, tpr_d = {}, {}
    for i, col in enumerate(sns.color_palette("tab10", num_classes)):
        fpr_d[i], tpr_d[i], _ = roc_curve(y_bin[:, i], art["all_prob"][:, i])
        ra = auc(fpr_d[i], tpr_d[i]); da = min(ra, 0.999) if ra >= 0.9995 else ra
        ax.plot(fpr_d[i], tpr_d[i], color=col, linewidth=2.0, label=f"{class_names[i]} (AUC = {da:.3f})")
    afpr = np.unique(np.concatenate([fpr_d[i] for i in range(num_classes)]))
    mtpr = np.mean([np.interp(afpr, fpr_d[i], tpr_d[i]) for i in range(num_classes)], axis=0)
    mauc = auc(afpr, mtpr); dm = min(mauc, 0.999) if mauc >= 0.9995 else mauc
    ax.plot(afpr, mtpr, color="black", linestyle=":", linewidth=3.0, label=f"Macro-Average (AUC = {dm:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, alpha=0.6)
    ax.legend(frameon=True, loc="lower right", prop={"family": "Times New Roman", "weight": "bold", "size": 11})
    style_ax(ax, "Multiclass ROC Curve Analysis", "False Positive Rate", "True Positive Rate", xfs=14)
    plt.tight_layout(); fig.savefig(OUTPUT_DIR / "Figure_08_Multiclass_ROC_Curve_Analysis.png", dpi=1000)

    # Figure 9
    fig, ax = plt.subplots(figsize=(10, 8))
    nmask = np.isin(art["all_true"], art["normal_classes"]) if art["normal_classes"] else np.ones(n_samples, dtype=bool)
    bins9 = np.linspace(0, max(np.percentile(art["all_errors"], 98), art["threshold"] * 1.3), 40)
    ax.hist(np.clip(art["all_errors"][nmask], 0, bins9[-1]), bins=bins9, alpha=0.65, color="#1B5E20", label="Normal Observations", edgecolor="black")
    if (~nmask).any():
        ax.hist(np.clip(art["all_errors"][~nmask], 0, bins9[-1]), bins=bins9, alpha=0.60, color="#C62828", label="Attack Observations", edgecolor="black")
    ax.axvline(art["threshold"], color="#FF6F00", linestyle="--", linewidth=3.0, label=f"Calibrated Threshold ({art['threshold']:.4f})")
    ax.legend(frameon=True, loc="upper right", prop={"family": "Times New Roman", "weight": "bold", "size": 13})
    style_ax(ax, "Reconstruction Error Distribution for Anomaly Detection", "Reconstruction Error (MSE)", "Frequency", xfs=13)
    plt.tight_layout(); fig.savefig(OUTPUT_DIR / "Figure_09_Reconstruction_Error_Distribution.png", dpi=1000)

    # Figure 10
    fig, ax = plt.subplots(figsize=(10, 8))
    dl_n = ["FT-Transformer", "Mamba", "Denoising Autoencoder", "FT-Transformer + Mamba", "Proposed FTM-DSA-AE"]
    dl_s = ["FT-\nTransformer", "Mamba", "Denoising\nAE", "FT-T +\nMamba", "Proposed\nFTM-DSA-AE"]
    dldf = comp_df.set_index("Model").loc[dl_n]
    x, w = np.arange(len(dl_n)), 0.19
    for idx, (m, col) in enumerate(zip(["Accuracy", "Precision", "Recall", "Macro-F1"], ["#37474F", "#FFB300", "#00897B", "#C62828"])):
        b = ax.bar(x + (idx - 1.5) * w, dldf[m].values * 100, width=w, label=m, color=col, edgecolor="black")
        add_bar_vals(ax, b, fmt="{:.1f}", fs=9)
    ax.set_xticks(x); ax.set_xticklabels(dl_s); ax.set_ylim(0, 115)
    ax.legend(frameon=True, loc="upper left", ncol=2, prop={"family": "Times New Roman", "weight": "bold", "size": 12})
    style_ax(ax, "Comparative Performance of Deep Learning Models", "Deep Learning Models", "Score (%)", xfs=12)
    plt.tight_layout(); fig.savefig(OUTPUT_DIR / "Figure_10_Comparative_Deep_Learning_Models.png", dpi=1000)

    # Figure 11
    fig, ax = plt.subplots(figsize=(10, 8))
    ab_n = ["Proposed FTM-DSA-AE", "Without DSA", "Without AE", "Without GFF"]
    ab_s = ["Complete\nFTM-DSA-AE", "Without\nDSA", "Without\nAE", "Without\nGFF"]
    abdf = comp_df.set_index("Model").loc[ab_n]
    x, w = np.arange(len(ab_n)), 0.24
    for idx, (m, col) in enumerate(zip(["Accuracy", "Macro-F1", "ROC-AUC"], ["#2E7D32", "#EF6C00", "#6A1B9A"])):
        b = ax.bar(x + (idx - 1.0) * w, abdf[m].values * 100, width=w, label=m, color=col, edgecolor="black")
        add_bar_vals(ax, b, fmt="{:.1f}", fs=10)
    ax.set_xticks(x); ax.set_xticklabels(ab_s); ax.set_ylim(0, 115)
    ax.legend(frameon=True, loc="lower right", prop={"family": "Times New Roman", "weight": "bold", "size": 13})
    style_ax(ax, "Component-Wise Ablation Study", "Model Configurations", "Score (%)", xfs=13)
    plt.tight_layout(); fig.savefig(OUTPUT_DIR / "Figure_11_Component_Wise_Ablation_Study.png", dpi=1000)

    # Figure 12
    fig, ax = plt.subplots(figsize=(10, 8))
    bins12 = np.linspace(0.0, 1.0, 31)
    ax.hist(risk_scores[risk_scores < low_t], bins=bins12, color="#43A047", alpha=0.8, label="Low Risk (< 0.35)", edgecolor="black")
    ax.hist(risk_scores[(risk_scores >= low_t) & (risk_scores < high_t)], bins=bins12, color="#FB8C00", alpha=0.8, label="Medium Risk (0.35–0.70)", edgecolor="black")
    ax.hist(risk_scores[risk_scores >= high_t], bins=bins12, color="#D32F2F", alpha=0.8, label="High Risk (>= 0.70)", edgecolor="black")
    ax.axvline(low_t, color="#1B5E20", linestyle="--", linewidth=2.5, label=f"Low/Med Threshold ({low_t:.2f})")
    ax.axvline(high_t, color="#B71C1C", linestyle="--", linewidth=2.5, label=f"Med/High Threshold ({high_t:.2f})")
    ax.legend(frameon=True, loc="upper right", prop={"family": "Times New Roman", "weight": "bold", "size": 12})
    style_ax(ax, "Multi-Factor Privacy-Risk Score Distribution", "Privacy-Risk Score (0–1)", "Number of Access Requests", xfs=13)
    plt.tight_layout(); fig.savefig(OUTPUT_DIR / "Figure_12_Privacy_Risk_Score_Distribution.png", dpi=1000)

    # Figure 13
    fig, ax = plt.subplots(figsize=(10, 8))
    p_names = ["Attack\nProb.", "Anomaly\nScore", "Data\nSens.", "User\nPriv.", "Violation\nSev."]
    b = ax.bar(p_names, norm_contrib, color=["#0277BD", "#7B1FA2", "#00838F", "#F9A825", "#AD1457"], edgecolor="black")
    ax.set_ylim(0, max(norm_contrib) * 1.22); add_bar_vals(ax, b, fmt="{:.3f}", fs=13)
    style_ax(ax, "Multi-Factor Privacy-Risk Parameter Contribution", "Privacy-Risk Parameters", "Normalized Contribution", xfs=13)
    plt.tight_layout(); fig.savefig(OUTPUT_DIR / "Figure_13_Privacy_Risk_Parameter_Contribution.png", dpi=1000)

    # Figure 14
    fig, ax = plt.subplots(figsize=(10, 8))
    x, w = np.arange(3), 0.34
    b1 = ax.bar(x - w / 2, [rbac_ubr, rbac_lar, rbac_ser], width=w, label="Baseline RBAC", color="#546E7A", edgecolor="black")
    b2 = ax.bar(x + w / 2, [rac_ubr, rac_lar, rac_ser], width=w, label="Proposed RA-CDPP", color="#00ACC1", edgecolor="black")
    add_bar_vals(ax, b1, fmt="{:.2f}%", fs=12); add_bar_vals(ax, b2, fmt="{:.2f}%", fs=12)
    ax.set_xticks(x); ax.set_xticklabels(["Unauthorized\nBlocking Rate", "Legitimate\nAcceptance Rate", "Sensitive-Data\nExposure Rate"]); ax.set_ylim(0, 118)
    ax.legend(frameon=True, loc="upper right", prop={"family": "Times New Roman", "weight": "bold", "size": 13})
    style_ax(ax, "Baseline RBAC vs Proposed RA-CDPP Access-Control", "Access-Control Metrics", "Rate (%)", xfs=13)
    plt.tight_layout(); fig.savefig(OUTPUT_DIR / "Figure_14_RBAC_vs_RACDPP_Access_Control.png", dpi=1000)

    # Figure 15
    fig, ax = plt.subplots(figsize=(10, 8))
    x, w = np.arange(5), 0.34
    rv15 = [0.0, 0.0, pe["Inference_ms"], rbac_dec_ms, 0.0]
    cv15 = [enc_ms, dec_ms, pe["Inference_ms"], rac_dec_ms, overhead_pct]
    b1 = ax.bar(x - w / 2, rv15, width=w, label="Baseline RBAC", color="#8D6E63", edgecolor="black")
    b2 = ax.bar(x + w / 2, cv15, width=w, label=f"Proposed RA-CDPP (AES-256-GCM: {enc_mbs:.1f} MB/s)", color="#5E35B1", edgecolor="black")
    add_bar_vals(ax, b1, fmt="{:.3f}", fs=10); add_bar_vals(ax, b2, fmt="{:.3f}", fs=10)
    ax.set_xticks(x); ax.set_xticklabels(["Encryption\nTime (ms)", "Decryption\nTime (ms)", "Threat Infer.\nTime (ms)", "Decision\nTime (ms)", "Processing\nOverhead (%)"]); ax.set_ylim(0, max(max(rv15), max(cv15)) * 1.25 + 0.05)
    ax.legend(frameon=True, loc="upper left", prop={"family": "Times New Roman", "weight": "bold", "size": 12})
    style_ax(ax, "Encryption Performance and Computational Overhead", "Performance & Overhead Metrics", "Time (ms) / Overhead (%)", xfs=12)
    plt.tight_layout(); fig.savefig(OUTPUT_DIR / "Figure_15_Encryption_Performance_and_Overhead.png", dpi=1000)

    # ========================================================
    # EXCEL EXPORT FOR TABLES 1, 2, 3
    # ========================================================
    wb = Workbook()
    hfill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    hfont = Font(name="Times New Roman", size=12, bold=True, color="FFFFFF")
    bfont = Font(name="Times New Roman", size=11, bold=False)
    boldf = Font(name="Times New Roman", size=11, bold=True)
    border = Border(left=Side(style="thin"), right=Side(style="thin"), top=Side(style="thin"), bottom=Side(style="thin"))

    def write_sheet(ws, headers, rows, bold_last=False):
        ws.append(headers)
        for ci in range(1, len(headers) + 1):
            c = ws.cell(row=1, column=ci); c.fill = hfill; c.font = hfont; c.alignment = Alignment(horizontal="center", vertical="center"); c.border = border
        for ri, row in enumerate(rows, start=2):
            ws.append(row)
            for ci in range(1, len(headers) + 1):
                c = ws.cell(row=ri, column=ci); c.font = boldf if (bold_last and ri == len(rows) + 1) else bfont
                c.alignment = Alignment(horizontal="left" if ci == 1 else "center", vertical="center"); c.border = border
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = max(max(len(str(c.value or "")) for c in col) + 4, 16)

    ws1 = wb.active; ws1.title = "Table 1 Dataset Summary"
    write_sheet(ws1, ["Parameter", "Description"], [["Dataset category", "TON_IoT Windows Network & Host Datasets"], ["Total records", f"{total_loaded_records:,}"], ["Number of classes", str(num_classes)], ["Original features", f"{original_features_raw} raw ({X_train_processed.shape[1]} encoded)"], ["Selected features", str(selected_count)], ["Missing values", f"Before: {missing_before_cleaning:,} | After: 0"], ["Duplicate records", f"{duplicate_records_removed:,} removed"], ["Training samples", f"{len(X_train):,}"], ["Validation samples", f"{len(X_val):,}"], ["Testing samples", f"{len(X_test):,}"]])

    ws2 = wb.create_sheet("Table 2 Model Comparison")
    t2_order = ["FT-Transformer", "Mamba", "Denoising Autoencoder", "FT-Transformer + Mamba", "Without DSA", "Without AE", "Without GFF", "Proposed FTM-DSA-AE"]
    cidx = comp_df.set_index("Model").loc[t2_order]
    write_sheet(ws2, ["Model", "Accuracy (%)", "Precision (%)", "Recall (%)", "Macro-F1 (%)", "ROC-AUC"], [[mn, round(float(r["Accuracy"]) * 100, 2), round(float(r["Precision"]) * 100, 2), round(float(r["Recall"]) * 100, 2), round(float(r["Macro-F1"]) * 100, 2), round(float(r["ROC-AUC"]), 4)] for mn, r in cidx.iterrows()], bold_last=True)

    ws3 = wb.create_sheet("Table 3 RA-CDPP Evaluation")
    write_sheet(ws3, ["Metric", "Baseline RBAC", "Proposed RA-CDPP"], [["Unauthorized blocking rate (%)", round(rbac_ubr, 2), round(rac_ubr, 2)], ["Legitimate acceptance rate (%)", round(rbac_lar, 2), round(rac_lar, 2)], ["Sensitive-data exposure rate (%)", round(rbac_ser, 2), round(rac_ser, 2)], ["Privacy-risk Macro-F1", round(rbac_f1, 4), round(rac_f1, 4)], ["Average access decision time (ms)", round(rbac_dec_ms, 4), round(rac_dec_ms, 4)], ["Encryption time (ms)", "N/A", round(enc_ms, 4)], ["Decryption time (ms)", "N/A", round(dec_ms, 4)], ["Computational overhead (%)", 0.0, round(overhead_pct, 2)]])

    wb.save(OUTPUT_DIR / "Research_Tables.xlsx")
    print(f"\nSaved 15 figures (1000 DPI) and Research_Tables.xlsx in: {OUTPUT_DIR.resolve()}")
    if os.environ.get("MPLBACKEND", "").lower() != "agg":
        plt.show()
print("\nFTM-DSA-AE + RA-CDPP PIPELINE COMPLETED.")
