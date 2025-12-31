# =============================================================================
# Sleep Apnea Detection - Final Universal Trainer
# Configurable for either a 3-Signal or 2-Signal Model
# FINAL DEPLOYMENT VERSION - SAVES BOTH MODEL AND SCALER
# =============================================================================

import os
import glob
import re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, roc_auc_score, f1_score
from scipy.signal import resample_poly
from imblearn.over_sampling import SMOTE
from tqdm import tqdm
from math import gcd
from collections import defaultdict

try:
    import pyedflib
except ImportError:
    raise SystemExit("pyedflib is required. Please install it using: pip install pyedflib")

# =============================================================================
# --- Configuration ---
# =============================================================================
class Config:
    # IMPORTANT: Make sure this path is correct for your system
    DATASET_PATH = "D:/sleep_apnea_main/dataset"
    
    # --- STRATEGY CONFIGURATION ---
    # Using a robust 3-signal model to handle data inconsistencies.
    # This will create zero-placeholders for missing signals and use all patients.
    REQUIRED_SIGNALS = ["ecg","sao2"]
    
    # --- File paths will update automatically based on your choice ---
    NUM_CHANNELS = len(REQUIRED_SIGNALS)
    PREPROCESS_PATH = f"./preprocessed_sleep_data_{NUM_CHANNELS}channel_robust.npz"
    MODEL_SAVE_PATH = f"./best_apnea_model_{NUM_CHANNELS}channel_robust.pth"
    # --- NEW: Path for the lightweight scaler file for deployment ---
    SCALER_SAVE_PATH = f"./apnea_scaler_{NUM_CHANNELS}channel.npz"


    # Rate for randomly dropping a channel during training to improve robustness
    CHANNEL_DROPOUT_RATE = 0.3

    EPOCH_SEC = 30
    TARGET_FS = 100.0
    
    # Reordered and made patterns more specific to prevent incorrect mapping.
    CHANNEL_HINTS = {
        r"(?i)SaO2|SpO2|OXIM": "sao2",
        r"(?i)ECG|EKG|X6": "ecg",
        # Added word boundaries (\b) to O1 and O2 to prevent matching 'SaO2'
        r"(?i)EEG|F3|F4|C3|C4|O1\b|O2\b|DC3": "eeg",
    }
    
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    EPOCHS = 40
    BATCH_SIZE = 64
    LEARNING_RATE = 1e-4

# =============================================================================
# --- Data Loading & Preprocessing ---
# =============================================================================

def map_channel(name: str) -> str:
    for pattern, key in Config.CHANNEL_HINTS.items():
        if re.search(pattern, name): return key
    return "unknown"

def load_patient_data(patient_dir: str):
    rec_file = glob.glob(os.path.join(patient_dir, "*.rec"))
    if not rec_file: return None, None, None

    grouped_channels = defaultdict(list)
    with pyedflib.EdfReader(rec_file[0]) as f:
        for i, label in enumerate(f.getSignalLabels()):
            key = map_channel(label)
            if key != "unknown": # Capture any channel that maps to something
                grouped_channels[key].append({
                    "data": f.readSignal(i).astype(np.float32), 
                    "fs": f.getSampleFrequency(i)
                })

    # Proceed if the patient has AT LEAST ONE of the required signals.
    if not any(grouped_channels[key] for key in Config.REQUIRED_SIGNALS):
        return None, None, None

    resampled_signals = {}
    for key, signal_list in grouped_channels.items():
        if signal_list:
            signal_info = signal_list[0]
            fs_in, data = signal_info["fs"], signal_info["data"]
            if fs_in != Config.TARGET_FS:
                up, down = int(Config.TARGET_FS * 100), int(fs_in * 100); g = gcd(up, down)
                data = resample_poly(data, up // g, down // g).astype(np.float32)
            resampled_signals[key] = data
    
    if not resampled_signals:
        return None, None, None

    min_len = min(len(s) for s in resampled_signals.values())
    
    final_signals = []
    for key in Config.REQUIRED_SIGNALS:
        if key in resampled_signals:
            final_signals.append(resampled_signals[key][:min_len])
        else:
            final_signals.append(np.zeros(min_len, dtype=np.float32))

    stacked_signals = np.vstack(final_signals).T
    
    epoch_len = int(Config.TARGET_FS * Config.EPOCH_SEC)
    num_epochs = len(stacked_signals) // epoch_len
    if num_epochs == 0: return None, None, None

    X = stacked_signals[:num_epochs * epoch_len].reshape(num_epochs, epoch_len, Config.NUM_CHANNELS)

    label_files = sorted(glob.glob(os.path.join(patient_dir, "*.txt")))
    if not label_files: return None, None, None
    y = np.concatenate([np.loadtxt(f) for f in label_files]).astype(int)
    y = (y > 0).astype(int)
    
    min_epochs = min(len(X), len(y))
    X, y = X[:min_epochs], y[:min_epochs]
    
    return X, y, os.path.basename(patient_dir)

def preprocess_and_save_data():
    if os.path.exists(Config.PREPROCESS_PATH):
        print(f" Found preprocessed data at '{Config.PREPROCESS_PATH}'. Deleting and regenerating to ensure consistency.")
        os.remove(Config.PREPROCESS_PATH)
    
    print(f"🛠 Preprocessing for a robust {Config.NUM_CHANNELS}-signal model...")
    patient_dirs = sorted([d for d in glob.glob(os.path.join(Config.DATASET_PATH, "*")) if os.path.isdir(d)])
    
    all_X, all_y, all_groups = [], [], []
    for patient_dir in tqdm(patient_dirs, desc="Processing Patients"):
        X, y, patient_id = load_patient_data(patient_dir)
        if X is not None and len(X) > 0:
            all_X.append(X); all_y.append(y); all_groups.extend([patient_id] * len(y))

    if not all_X:
        print("\n--- FATAL ERROR ---")
        print(f"No patients were found with any of the required signals: {Config.REQUIRED_SIGNALS}")
        exit()

    X_full = np.concatenate(all_X, axis=0)
    y_full = np.concatenate(all_y, axis=0)
    groups_full = np.array(all_groups)

    # Calculate scaler values from the full dataset (shape: batch, time, channels)
    median = np.median(X_full, axis=(0, 1), keepdims=True)
    mad = np.median(np.abs(X_full - median), axis=(0, 1), keepdims=True) + 1e-9
    X_scaled = (X_full - median) / mad
    
    # Transpose to the (batch, channels, time) shape required by the Conv1d model
    X_scaled = X_scaled.transpose(0, 2, 1)

    print(f"Saving full preprocessed data for training to '{Config.PREPROCESS_PATH}'...")
    # Save the large file with all data for the training process
    np.savez(Config.PREPROCESS_PATH, X=X_scaled, y=y_full, groups=groups_full)
    
    # --- NEW: Save the small scaler file for deployment on the Pi ---
    print(f"Saving lightweight scaler for deployment to '{Config.SCALER_SAVE_PATH}'...")
    np.savez(Config.SCALER_SAVE_PATH, scaler_median=median, scaler_mad=mad)
    
    return X_scaled, y_full, groups_full, median, mad


# =============================================================================
# --- Model, Loss, and Training Loop ---
# =============================================================================
class SEBlock(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        self.fc1 = nn.Linear(c, c // r)
        self.fc2 = nn.Linear(c // r, c)

    def forward(self, x):
        y = x.mean(dim=2); y = F.relu(self.fc1(y)); y = torch.sigmoid(self.fc2(y))
        return x * y.unsqueeze(2)

class TCNBlock(nn.Module):
    def __init__(self, i, o, k=7, d=1, p=0.2):
        super().__init__()
        self.pad = (k - 1) * d // 2; self.c1 = nn.Conv1d(i, o, k, padding=self.pad, dilation=d)
        self.b1 = nn.BatchNorm1d(o); self.se = SEBlock(o); self.d1 = nn.Dropout(p)
        self.res = nn.Conv1d(i, o, 1) if i != o else None
    
    def forward(self, x):
        r = self.res(x) if self.res else x; o = F.relu(self.b1(self.c1(x)))
        o = self.se(o); o = self.d1(o); return F.relu(o + r)

class ApneaNetV2(nn.Module):
    def __init__(self, in_c, num_c=1):
        super().__init__()
        self.tcn = nn.Sequential(
            TCNBlock(in_c, 32, k=7, d=1), TCNBlock(32, 32, k=7, d=2),
            TCNBlock(32, 64, k=7, d=4), TCNBlock(64, 64, k=7, d=8))
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.5), nn.Linear(64, num_c))

    def forward(self, x):
        x = self.tcn(x); x = self.pool(x).squeeze(-1); return self.fc(x)

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__(); self.alpha, self.gamma = alpha, gamma
        
    def forward(self, i, t):
        bce = F.binary_cross_entropy_with_logits(i, t, reduction="none")
        pt = torch.exp(-bce); loss = self.alpha * (1 - pt)**self.gamma * bce
        return loss.mean()

def find_best_threshold(y_true, y_probs):
    best_f1, best_t = 0, 0.5
    for t in np.linspace(0.1, 0.9, 81):
        f1 = f1_score(y_true, (y_probs >= t).astype(int), zero_division=0)
        if f1 > best_f1: best_f1, best_t = f1, t
    return best_t

def train_and_evaluate():
    # The function now returns scaler values, but we don't need them for training itself
    X, y, groups, _, _ = preprocess_and_save_data()
    print(f"Dataset ready. Using {len(np.unique(groups))} patients. Shape: {X.shape}, Pos rate: {y.mean():.4f}")
    
    gss_test = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tv_idx, test_idx = next(gss_test.split(X, y, groups))
    X_tv, y_tv, g_tv = X[tv_idx], y[tv_idx], groups[tv_idx]; X_test, y_test = X[test_idx], y[test_idx]
    
    gss_val = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, v_idx = next(gss_val.split(X_tv, y_tv, g_tv))
    X_tr, y_tr, X_v, y_v = X_tv[tr_idx], y_tv[tr_idx], X_tv[v_idx], y_tv[v_idx]

    print("Applying SMOTE..."); ns, nc, nt = X_tr.shape
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_tr.reshape(ns, nc * nt), y_tr)
    X_tr_sm, y_tr_sm = X_res.reshape(-1, nc, nt), y_res
    print(f"SMOTE complete. New training set size: {X_tr_sm.shape}")
    
    dl_tr = DataLoader(TensorDataset(torch.from_numpy(X_tr_sm), torch.from_numpy(y_tr_sm)), batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    dl_v = DataLoader(TensorDataset(torch.from_numpy(X_v), torch.from_numpy(y_v)), batch_size=Config.BATCH_SIZE * 2, num_workers=2, pin_memory=True)
    dl_test = DataLoader(TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)), batch_size=Config.BATCH_SIZE * 2)

    model = ApneaNetV2(in_c=X.shape[1]).to(Config.DEVICE)
    crit, opt = FocalLoss(), AdamW(model.parameters(), lr=Config.LEARNING_RATE)
    sched = CosineAnnealingLR(opt, T_max=Config.EPOCHS, eta_min=1e-6); best_v_f1 = 0
    scaler = torch.cuda.amp.GradScaler(enabled=(Config.DEVICE == "cuda"))

    for epoch in range(Config.EPOCHS):
        model.train(); tr_loss = 0
        pbar = tqdm(dl_tr, desc=f"Epoch {epoch+1}/{Config.EPOCHS} [Train]")
        for xb, yb in pbar:
            xb, yb = xb.to(Config.DEVICE), yb.to(Config.DEVICE).float().unsqueeze(1)
            
            if model.training and Config.CHANNEL_DROPOUT_RATE > 0:
                for i in range(xb.size(0)):
                    if torch.rand(1).item() < Config.CHANNEL_DROPOUT_RATE:
                        available_channels = torch.where(xb[i].abs().sum(dim=1) > 0)[0]
                        if len(available_channels) > 1:
                            ch_idx_to_drop = torch.randint(0, len(available_channels), (1,)).item()
                            channel_to_drop = available_channels[ch_idx_to_drop]
                            xb[i, channel_to_drop, :] = 0

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(Config.DEVICE == "cuda")):
                loss = crit(model(xb), yb)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tr_loss += loss.item(); pbar.set_postfix(loss=loss.item())
        sched.step()

        model.eval(); all_v_p, all_v_y = [], []
        with torch.no_grad():
            for xb, yb in dl_v:
                with torch.cuda.amp.autocast(enabled=(Config.DEVICE == "cuda")):
                    all_v_p.append(torch.sigmoid(model(xb.to(Config.DEVICE))).cpu().numpy())
                all_v_y.append(yb.numpy())
        
        all_v_p = np.concatenate(all_v_p).flatten(); all_v_y = np.concatenate(all_v_y).flatten()
        v_auc = roc_auc_score(all_v_y, all_v_p) if len(np.unique(all_v_y)) > 1 else 0.5
        v_f1 = f1_score(all_v_y, (all_v_p >= 0.5), zero_division=0)
        print(f"Epoch {epoch+1}: Train Loss={(tr_loss/len(dl_tr)):.4f}, Val AUC={v_auc:.4f}, Val F1={v_f1:.4f}")
        if v_f1 > best_v_f1:
            best_v_f1 = v_f1; torch.save(model.state_dict(), Config.MODEL_SAVE_PATH)
            print(f" New best model saved with Val F1: {best_v_f1:.4f}")

    print("\n--- Final Evaluation ---")
    model.load_state_dict(torch.load(Config.MODEL_SAVE_PATH))
    model.eval(); all_v_p, all_v_y = [], []
    with torch.no_grad():
        for xb, yb in dl_v: all_v_p.append(torch.sigmoid(model(xb.to(Config.DEVICE))).cpu().numpy()); all_v_y.append(yb.numpy())
    opt_t = find_best_threshold(np.concatenate(all_v_y).flatten(), np.concatenate(all_v_p).flatten())
    print(f"Optimal Threshold from validation set: {opt_t:.2f}")
    
    all_test_p, all_test_y = [], []
    with torch.no_grad():
        for xb, yb in dl_test: all_test_p.append(torch.sigmoid(model(xb.to(Config.DEVICE))).cpu().numpy()); all_test_y.append(yb.numpy())
    all_test_p = np.concatenate(all_test_p).flatten(); all_test_y = np.concatenate(all_test_y).flatten()
    
    print("\n--- Final Test Report ---")
    print(classification_report(all_test_y, (all_test_p >= opt_t).astype(int), digits=4))
    print(f"Final Test ROC AUC: {roc_auc_score(all_test_y, all_test_p):.4f}")

if __name__ == "__main__":
    print(f"Using device: {Config.DEVICE}")
    model_dir = os.path.dirname(Config.MODEL_SAVE_PATH)
    if model_dir: os.makedirs(model_dir, exist_ok=True)
    train_and_evaluate()

