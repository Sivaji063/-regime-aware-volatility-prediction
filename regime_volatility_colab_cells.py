# ============================================================
# REGIME-AWARE VOLATILITY PREDICTION SYSTEM
# Final Year Project — Quantitative Finance & Deep Learning
# Copy each cell block into a separate Google Colab cell
# ============================================================


# ────────────────────────────────────────────────────────────
# CELL 1 — Install Dependencies
# ────────────────────────────────────────────────────────────
# !pip install yfinance pandas numpy scikit-learn matplotlib seaborn torch tqdm -q


# ────────────────────────────────────────────────────────────
# CELL 2 — Imports & Configuration
# ────────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import yfinance as yf

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, roc_curve)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm.notebook import tqdm

import random, os

# ── Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'✅ Device: {DEVICE}')

plt.style.use('seaborn-v0_8-darkgrid')
COLORS = {
    'high':    '#E74C3C',
    'low':     '#2ECC71',
    'neutral': '#3498DB',
    'accent':  '#F39C12'
}


# ────────────────────────────────────────────────────────────
# CELL 3 — Hyperparameters & Config
# ────────────────────────────────────────────────────────────
TICKER          = 'SPY'        # Change to '^NSEI' for NIFTY 50
START_DATE      = '2010-01-01'
END_DATE        = '2024-12-31'
SEQ_LEN         = 30           # Look-back window (trading days)
MASK_RATIO      = 0.20         # 20% masking for self-supervised pretraining
BATCH_SIZE      = 64
PRETRAIN_EPOCHS = 40
FINETUNE_EPOCHS = 30
LR_PRETRAIN     = 1e-3
LR_FINETUNE     = 5e-4
HIDDEN_SIZE     = 128
NUM_LAYERS      = 2
DROPOUT         = 0.3
TRANS_COST      = 0.001        # 0.1% transaction cost per trade

print("✅ Config loaded")
print(f"   Ticker: {TICKER} | Seq Len: {SEQ_LEN} | Hidden: {HIDDEN_SIZE}")
print(f"   Pretrain Epochs: {PRETRAIN_EPOCHS} | Finetune Epochs: {FINETUNE_EPOCHS}")


# ────────────────────────────────────────────────────────────
# CELL 4 — Download Market Data
# ────────────────────────────────────────────────────────────
print(f'Downloading {TICKER} from {START_DATE} to {END_DATE}...')
raw = yf.download(TICKER, start=START_DATE, end=END_DATE, auto_adjust=True)

# Fix for newer yfinance versions that return MultiIndex columns
if isinstance(raw.columns, pd.MultiIndex):
    raw.columns = [col[0].lower() for col in raw.columns]
else:
    raw.columns = [c.lower() for c in raw.columns]

raw.dropna(inplace=True)
print(f'✅ Downloaded {len(raw):,} trading days')
print(f'   Columns: {list(raw.columns)}')
print(raw.tail())


# ────────────────────────────────────────────────────────────
# CELL 5 — Feature Engineering
# ────────────────────────────────────────────────────────────
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all technical features used as model inputs."""
    d = df.copy()

    # Returns
    d['return']      = d['close'].pct_change()
    d['log_return']  = np.log(d['close'] / d['close'].shift(1))

    # Rolling Volatility
    d['vol_20']      = d['return'].rolling(20).std()
    d['vol_5']       = d['return'].rolling(5).std()

    # Moving Averages
    d['ma_10']       = d['close'].rolling(10).mean()
    d['ma_20']       = d['close'].rolling(20).mean()
    d['ma_ratio']    = d['ma_10'] / d['ma_20']

    # RSI (14-day)
    delta = d['close'].diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / (loss + 1e-8)
    d['rsi'] = 100 - (100 / (1 + rs))

    # Volume Change
    d['vol_change']  = d['volume'].pct_change()

    # High-Low Range
    d['hl_range']    = (d['high'] - d['low']) / d['close']

    # Momentum
    d['momentum_10'] = d['close'].pct_change(10)

    d.dropna(inplace=True)
    return d


data = build_features(raw)

FEATURE_COLS = [
    'return', 'log_return', 'vol_20', 'vol_5',
    'ma_ratio', 'rsi', 'vol_change', 'hl_range', 'momentum_10'
]

print(f'✅ Features: {FEATURE_COLS}')
print(f'   Dataset shape: {data.shape}')
print(data[FEATURE_COLS].describe().round(4))


# ────────────────────────────────────────────────────────────
# CELL 6 — Regime Labels & Visualisation
# ────────────────────────────────────────────────────────────
median_vol   = data['vol_20'].median()
data['regime'] = (data['vol_20'] > median_vol).astype(int)   # 1=High, 0=Low

print(f'Volatility median : {median_vol:.5f}')
print(f"Regime distribution:\n{data['regime'].value_counts()}")

fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

axes[0].plot(data.index, data['close'], color=COLORS['neutral'], lw=1.2, label='Close Price')
axes[0].fill_between(data.index, data['close'].min(), data['close'].max(),
                     where=data['regime'] == 1, alpha=0.15,
                     color=COLORS['high'], label='High Vol Regime')
axes[0].set_title(f'{TICKER} — Price with Volatility Regimes', fontsize=13, fontweight='bold')
axes[0].legend(); axes[0].set_ylabel('Price ($)')

axes[1].plot(data.index, data['vol_20'], color=COLORS['accent'], lw=1.2, label='20-day Vol')
axes[1].axhline(median_vol, ls='--', color='black', alpha=0.6,
                label=f'Median = {median_vol:.4f}')
axes[1].set_ylabel('Rolling Volatility'); axes[1].legend()

regime_colors = [COLORS['high'] if r == 1 else COLORS['low'] for r in data['regime']]
axes[2].bar(data.index, 1, color=regime_colors, alpha=0.8, width=1)
axes[2].set_yticks([0, 1]); axes[2].set_yticklabels(['Low', 'High'])
axes[2].set_ylabel('Regime'); axes[2].set_xlabel('Date')

plt.tight_layout()
plt.show()


# ────────────────────────────────────────────────────────────
# CELL 7 — Scale & Build Sequences
# ────────────────────────────────────────────────────────────
scaler      = StandardScaler()
scaled_feats = scaler.fit_transform(data[FEATURE_COLS])

def make_sequences(features: np.ndarray, labels: np.ndarray, seq_len: int):
    X, y = [], []
    for i in range(len(features) - seq_len):
        X.append(features[i : i + seq_len])
        y.append(labels[i + seq_len])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

X_all, y_all = make_sequences(scaled_feats, data['regime'].values, SEQ_LEN)
print(f'Sequences → X: {X_all.shape},  y: {y_all.shape}')

# Chronological split — no data leakage
n       = len(X_all)
n_train = int(n * 0.70)
n_val   = int(n * 0.15)

X_train, y_train = X_all[:n_train],                 y_all[:n_train]
X_val,   y_val   = X_all[n_train:n_train + n_val],  y_all[n_train:n_train + n_val]
X_test,  y_test  = X_all[n_train + n_val:],          y_all[n_train + n_val:]

print(f'Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}')


# ────────────────────────────────────────────────────────────
# CELL 8 — PyTorch Datasets & DataLoaders
# ────────────────────────────────────────────────────────────
class SequenceDataset(Dataset):
    def __init__(self, X, y=None):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32) if y is not None else None

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.y is not None:
            return self.X[idx], self.y[idx]
        return self.X[idx]


class MaskedSequenceDataset(Dataset):
    """Returns (masked_seq, original_seq) pairs for self-supervised pretraining."""
    def __init__(self, X, mask_ratio=0.20):
        self.X          = torch.tensor(X, dtype=torch.float32)
        self.mask_ratio = mask_ratio

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        original = self.X[idx].clone()
        masked   = original.clone()
        seq_len, _ = original.shape
        n_mask   = max(1, int(seq_len * self.mask_ratio))
        mask_idx = torch.randperm(seq_len)[:n_mask]
        masked[mask_idx] = 0.0
        return masked, original


pretrain_ds = MaskedSequenceDataset(X_train, MASK_RATIO)
train_ds    = SequenceDataset(X_train, y_train)
val_ds      = SequenceDataset(X_val,   y_val)
test_ds     = SequenceDataset(X_test,  y_test)

pretrain_loader = DataLoader(pretrain_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
train_loader    = DataLoader(train_ds,    batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
val_loader      = DataLoader(val_ds,      batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader     = DataLoader(test_ds,     batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print('✅ DataLoaders ready')


# ────────────────────────────────────────────────────────────
# CELL 9 — Model Architecture
# ────────────────────────────────────────────────────────────
class LSTMEncoder(nn.Module):
    """Shared LSTM encoder used for pretraining and fine-tuning."""
    def __init__(self, input_size, hidden_size, num_layers, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out, (hn, _) = self.lstm(x)
        return out, hn


class MaskedReconstructionModel(nn.Module):
    """Self-supervised: encode → decode → reconstruct full sequence."""
    def __init__(self, input_size, hidden_size, num_layers, dropout=0.3):
        super().__init__()
        self.encoder = LSTMEncoder(input_size, hidden_size, num_layers, dropout)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, input_size),
        )

    def forward(self, x):
        enc_out, _ = self.encoder(x)    # (batch, seq_len, hidden)
        return self.decoder(enc_out)    # (batch, seq_len, input_size)


class RegimeClassifier(nn.Module):
    """Fine-tuned head: pretrained encoder + binary classification."""
    def __init__(self, encoder: LSTMEncoder, hidden_size, dropout=0.3):
        super().__init__()
        self.encoder    = encoder
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x):
        _, hn  = self.encoder(x)
        last_h = hn[-1]                 # last layer hidden: (batch, hidden)
        return self.classifier(last_h).squeeze(-1)

    def predict_proba(self, x):
        return torch.sigmoid(self.forward(x))


INPUT_SIZE     = len(FEATURE_COLS)
pretrain_model = MaskedReconstructionModel(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, DROPOUT).to(DEVICE)

total_params = sum(p.numel() for p in pretrain_model.parameters() if p.requires_grad)
print(f'✅ Model ready — {total_params:,} trainable parameters')
print(pretrain_model)


# ────────────────────────────────────────────────────────────
# CELL 10 — Self-Supervised Pretraining (Masked Reconstruction)
# ────────────────────────────────────────────────────────────
def pretrain(model, loader, epochs, lr, device):
    optimizer  = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler  = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion  = nn.MSELoss()
    history    = []

    print('\n🔬 Pretraining (Masked Reconstruction)...')
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for masked, original in tqdm(loader, desc=f'Epoch {epoch}/{epochs}', leave=False):
            masked, original = masked.to(device), original.to(device)
            optimizer.zero_grad()
            recon = model(masked)
            loss  = criterion(recon, original)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item() * len(masked)

        avg_loss = epoch_loss / len(loader.dataset)
        history.append(avg_loss)
        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            print(f'  Epoch {epoch:3d}/{epochs} | Reconstruction Loss: {avg_loss:.5f}')

    return history


pretrain_history = pretrain(pretrain_model, pretrain_loader, PRETRAIN_EPOCHS, LR_PRETRAIN, DEVICE)

torch.save(pretrain_model.encoder.state_dict(), 'pretrained_encoder.pt')
print('\n✅ Pretrained encoder saved → pretrained_encoder.pt')


# ────────────────────────────────────────────────────────────
# CELL 11 — Pretraining Loss Plot
# ────────────────────────────────────────────────────────────
plt.figure(figsize=(10, 4))
plt.plot(pretrain_history, color=COLORS['neutral'], lw=2, marker='o', markersize=3)
plt.title('Self-Supervised Pretraining Loss (MSE)', fontsize=13, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Reconstruction MSE')
plt.grid(True)
plt.tight_layout()
plt.show()
print(f'Final pretrain loss: {pretrain_history[-1]:.5f}')


# ────────────────────────────────────────────────────────────
# CELL 12 — Fine-Tuning: Regime Classifier
# ────────────────────────────────────────────────────────────
def evaluate_classifier(model, loader, criterion, device):
    model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []
    with torch.no_grad():
        for X, y in loader:
            X, y   = X.to(device), y.to(device)
            logits = model(X)
            loss   = criterion(logits, y)
            total_loss += loss.item() * len(X)
            probs  = torch.sigmoid(logits).cpu().numpy()
            all_preds.extend(probs)
            all_labels.extend(y.cpu().numpy())
    avg_loss     = total_loss / len(loader.dataset)
    preds_binary = (np.array(all_preds) > 0.5).astype(int)
    accuracy     = (preds_binary == np.array(all_labels)).mean()
    return avg_loss, accuracy, np.array(all_preds), np.array(all_labels)


def finetune(model, train_loader, val_loader, epochs, lr, criterion, device):
    # Phase 1: freeze encoder for warm-up
    for param in model.encoder.parameters():
        param.requires_grad = False

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=1e-4
    )
    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}

    print('\n🎯 Fine-Tuning Regime Classifier...')
    for epoch in range(1, epochs + 1):

        # Unfreeze encoder after 5 warm-up epochs
        if epoch == 6:
            for param in model.encoder.parameters():
                param.requires_grad = True
            optimizer = optim.AdamW(model.parameters(), lr=lr * 0.3, weight_decay=1e-4)
            print('  🔓 Encoder unfrozen for full fine-tuning')

        model.train()
        train_loss = 0.0
        for X, y in tqdm(train_loader, desc=f'Epoch {epoch}/{epochs}', leave=False):
            X, y   = X.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(X)
            loss   = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * len(X)

        train_loss /= len(train_loader.dataset)
        val_loss, val_acc, _, _ = evaluate_classifier(model, val_loader, criterion, device)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        if epoch % 5 == 0 or epoch == 1:
            print(f'  Epoch {epoch:3d}/{epochs} | Train: {train_loss:.4f} | '
                  f'Val: {val_loss:.4f} | Acc: {val_acc:.4f}')

    return history


# Load pretrained encoder → build classifier
pretrained_encoder = LSTMEncoder(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, DROPOUT).to(DEVICE)
pretrained_encoder.load_state_dict(
    torch.load('pretrained_encoder.pt', map_location=DEVICE)
)

classifier = RegimeClassifier(pretrained_encoder, HIDDEN_SIZE, DROPOUT).to(DEVICE)

pos_weight_val = (y_train == 0).sum() / (y_train == 1).sum()
criterion_ft   = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor(pos_weight_val).to(DEVICE)
)
print(f'Class balance (neg/pos): {pos_weight_val:.3f}')

ft_history = finetune(
    classifier, train_loader, val_loader,
    FINETUNE_EPOCHS, LR_FINETUNE, criterion_ft, DEVICE
)

torch.save(classifier.state_dict(), 'regime_classifier.pt')
print('\n✅ Classifier saved → regime_classifier.pt')


# ────────────────────────────────────────────────────────────
# CELL 13 — Fine-Tuning Loss & Accuracy Plot
# ────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))

ax1.plot(ft_history['train_loss'], label='Train', color=COLORS['neutral'], lw=2)
ax1.plot(ft_history['val_loss'],   label='Val',   color=COLORS['accent'],  lw=2)
ax1.set_title('Fine-Tuning Loss', fontweight='bold')
ax1.set_xlabel('Epoch'); ax1.set_ylabel('BCE Loss'); ax1.legend()

ax2.plot(ft_history['val_acc'], color=COLORS['low'], lw=2, marker='o', markersize=3)
ax2.axhline(0.5, ls='--', color='gray', alpha=0.5, label='Random baseline')
ax2.set_title('Validation Accuracy', fontweight='bold')
ax2.set_xlabel('Epoch'); ax2.set_ylabel('Accuracy'); ax2.legend()

plt.tight_layout()
plt.show()
print(f'Best Val Accuracy: {max(ft_history["val_acc"]):.4f}')


# ────────────────────────────────────────────────────────────
# CELL 14 — Test Set Evaluation
# ────────────────────────────────────────────────────────────
_, test_acc, test_probs, test_labels = evaluate_classifier(
    classifier, test_loader, criterion_ft, DEVICE
)
test_preds = (test_probs > 0.5).astype(int)

print('=' * 55)
print('       TEST SET CLASSIFICATION REPORT')
print('=' * 55)
print(classification_report(test_labels, test_preds,
                             target_names=['Low Vol', 'High Vol']))
print(f'ROC-AUC Score: {roc_auc_score(test_labels, test_probs):.4f}')
print('=' * 55)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

cm = confusion_matrix(test_labels, test_preds)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Low Vol', 'High Vol'],
            yticklabels=['Low Vol', 'High Vol'], ax=axes[0])
axes[0].set_title('Confusion Matrix', fontweight='bold')
axes[0].set_ylabel('True Label'); axes[0].set_xlabel('Predicted Label')

fpr, tpr, _ = roc_curve(test_labels, test_probs)
auc_score   = roc_auc_score(test_labels, test_probs)
axes[1].plot(fpr, tpr, color=COLORS['neutral'], lw=2.5, label=f'AUC = {auc_score:.4f}')
axes[1].fill_between(fpr, tpr, alpha=0.1, color=COLORS['neutral'])
axes[1].plot([0, 1], [0, 1], ls='--', color='gray', alpha=0.6, label='Random')
axes[1].set_title('ROC Curve', fontweight='bold')
axes[1].set_xlabel('False Positive Rate'); axes[1].set_ylabel('True Positive Rate')
axes[1].legend()

plt.tight_layout()
plt.show()


# ────────────────────────────────────────────────────────────
# CELL 15 — Build Strategy DataFrame
# ────────────────────────────────────────────────────────────
test_start_idx = n_train + n_val + SEQ_LEN
test_dates     = data.index[test_start_idx : test_start_idx + len(test_probs)]

strat_df = pd.DataFrame({
    'close':         data.loc[test_dates, 'close'].values,
    'return':        data.loc[test_dates, 'return'].values,
    'vol_20':        data.loc[test_dates, 'vol_20'].values,
    'true_regime':   test_labels,
    'pred_regime':   test_preds,
    'pred_prob':     test_probs,
    'momentum_10':   data.loc[test_dates, 'momentum_10'].values,
}, index=test_dates)

print(f'Strategy period: {test_dates[0].date()} → {test_dates[-1].date()}')
print(f'Total trading days: {len(strat_df):,}')


# ────────────────────────────────────────────────────────────
# CELL 16 — Run Backtest & Compute Metrics
# ────────────────────────────────────────────────────────────
def run_strategy(df, trans_cost=0.001):
    """
    Regime-aware momentum strategy:
    - Long when 10-day momentum > 0, else cash
    - 100% size in Low Vol | 50% size in High Vol
    """
    d = df.copy()

    # Rename 'return' to avoid any pandas/keyword conflicts
    if 'return' in d.columns:
        d = d.rename(columns={'return': 'daily_ret'})

    d['signal']        = (d['momentum_10'] > 0).astype(float)
    d['position_size'] = np.where(d['pred_regime'] == 1, 0.50, 1.00)
    d['position']      = d['signal'] * d['position_size']

    d['trade']         = d['position'].diff().abs().fillna(0)
    d['tc']            = d['trade'] * trans_cost

    d['strat_return']  = d['position'].shift(1).fillna(0) * d['daily_ret'] - d['tc']
    d['bh_return']     = d['daily_ret']

    d['mom_position']  = d['signal'].shift(1).fillna(0)
    d['mom_tc']        = d['mom_position'].diff().abs().fillna(0) * trans_cost
    d['mom_return']    = d['mom_position'] * d['daily_ret'] - d['mom_tc']

    d['cum_strat']     = (1 + d['strat_return'].fillna(0)).cumprod()
    d['cum_bh']        = (1 + d['bh_return'].fillna(0)).cumprod()
    d['cum_mom']       = (1 + d['mom_return'].fillna(0)).cumprod()
    return d


def compute_metrics(returns: pd.Series):
    r = returns.dropna()
    if len(r) == 0:
        return {}
    total  = (1 + r).prod() - 1
    n_days = len(r)
    annual = (1 + total) ** (252 / max(n_days, 1)) - 1
    sharpe = r.mean() / (r.std() + 1e-8) * np.sqrt(252)
    cum      = (1 + r).cumprod()
    roll_max = cum.cummax()
    drawdown = (cum - roll_max) / (roll_max + 1e-8)
    max_dd   = drawdown.min()
    calmar   = annual / abs(max_dd + 1e-8)
    win_rt   = (r > 0).mean()
    return {
        'Total Return':      f'{total*100:.2f}%',
        'Annualised Return': f'{annual*100:.2f}%',
        'Sharpe Ratio':      f'{sharpe:.3f}',
        'Max Drawdown':      f'{max_dd*100:.2f}%',
        'Calmar Ratio':      f'{calmar:.3f}',
        'Win Rate':          f'{win_rt*100:.2f}%',
    }


# Debug: confirm strat_df looks correct before running
print("strat_df columns:", list(strat_df.columns))
print("strat_df shape  :", strat_df.shape)
print("strat_df NaNs   :\n", strat_df.isnull().sum())

results = run_strategy(strat_df, TRANS_COST)

metrics = {
    'Regime-Aware Strategy': compute_metrics(results['strat_return']),
    'Momentum Baseline':     compute_metrics(results['mom_return']),
    'Buy & Hold':            compute_metrics(results['bh_return']),
}
summary_df = pd.DataFrame(metrics).T

print('\n' + '='*65)
print('                   PERFORMANCE SUMMARY')
print('='*65)
print(summary_df.to_string())
print('='*65)


# ────────────────────────────────────────────────────────────
# CELL 17 — Backtest Visualisation
# ────────────────────────────────────────────────────────────
def drawdown_series(ret):
    cum = (1 + ret.fillna(0)).cumprod()
    return (cum - cum.cummax()) / cum.cummax()


fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)

# Cumulative Returns
axes[0].plot(results.index, results['cum_strat'], color=COLORS['low'],
             lw=2.2, label='Regime-Aware Strategy')
axes[0].plot(results.index, results['cum_mom'],   color=COLORS['accent'],
             lw=1.8, ls='--', label='Momentum Baseline')
axes[0].plot(results.index, results['cum_bh'],    color=COLORS['neutral'],
             lw=1.5, ls=':',  label='Buy & Hold')
axes[0].fill_between(results.index, results['cum_strat'], results['cum_bh'],
                     alpha=0.08, color=COLORS['low'],
                     where=results['cum_strat'] >= results['cum_bh'])
axes[0].set_title('Cumulative Returns Comparison', fontsize=13, fontweight='bold')
axes[0].set_ylabel('Portfolio Value ($1 start)'); axes[0].legend()

# Regime Probabilities
axes[1].fill_between(results.index, 0, results['pred_prob'],
                     where=results['pred_prob'] >= 0.5,
                     alpha=0.6, color=COLORS['high'], label='Predicted High Vol')
axes[1].fill_between(results.index, 0, results['pred_prob'],
                     where=results['pred_prob'] < 0.5,
                     alpha=0.6, color=COLORS['low'], label='Predicted Low Vol')
axes[1].axhline(0.5, color='black', ls='--', lw=1, alpha=0.5)
axes[1].set_ylabel('Regime Probability')
axes[1].set_title('Predicted Volatility Regime Probabilities', fontsize=12, fontweight='bold')
axes[1].legend(loc='upper left')

# Drawdown
dd_strat = drawdown_series(results['strat_return'])
dd_bh    = drawdown_series(results['bh_return'])
axes[2].fill_between(results.index, dd_strat, 0, alpha=0.4,
                     color=COLORS['low'],  label='Strategy Drawdown')
axes[2].fill_between(results.index, dd_bh,    0, alpha=0.2,
                     color=COLORS['high'], label='Buy & Hold Drawdown')
axes[2].set_ylabel('Drawdown'); axes[2].set_xlabel('Date')
axes[2].set_title('Drawdown Comparison', fontsize=12, fontweight='bold')
axes[2].legend()

plt.tight_layout()
plt.savefig('backtest_results.png', dpi=150, bbox_inches='tight')
plt.show()


# ────────────────────────────────────────────────────────────
# CELL 18 — Monthly Return Heatmap
# ────────────────────────────────────────────────────────────
monthly    = results['strat_return'].resample('ME').apply(lambda x: (1+x).prod()-1)
monthly_df = monthly.to_frame()
monthly_df['Year']  = monthly_df.index.year
monthly_df['Month'] = monthly_df.index.month
pivot = monthly_df.pivot_table(values='strat_return', index='Year', columns='Month')
pivot.columns = ['Jan','Feb','Mar','Apr','May','Jun',
                 'Jul','Aug','Sep','Oct','Nov','Dec']

plt.figure(figsize=(14, max(4, len(pivot) * 0.5)))
sns.heatmap(pivot * 100, annot=True, fmt='.1f', cmap='RdYlGn',
            center=0, linewidths=0.5, annot_kws={'size': 8})
plt.title('Monthly Returns Heatmap — Regime-Aware Strategy (%)',
          fontsize=12, fontweight='bold')
plt.ylabel('Year'); plt.xlabel('')
plt.tight_layout()
plt.show()


# ────────────────────────────────────────────────────────────
# CELL 19 — Regime Analysis (Return Distributions & Boxplot)
# ────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

low_returns  = results.loc[results['pred_regime'] == 0, 'return'] * 100
high_returns = results.loc[results['pred_regime'] == 1, 'return'] * 100

axes[0].hist(low_returns,  bins=50, alpha=0.6, color=COLORS['low'],
             label=f'Low Vol  (n={len(low_returns):,})',  density=True)
axes[0].hist(high_returns, bins=50, alpha=0.6, color=COLORS['high'],
             label=f'High Vol (n={len(high_returns):,})', density=True)
axes[0].set_title('Return Distribution by Predicted Regime', fontweight='bold')
axes[0].set_xlabel('Daily Return (%)'); axes[0].legend()

axes[1].boxplot(
    [results.loc[results['pred_regime'] == 0, 'vol_20'],
     results.loc[results['pred_regime'] == 1, 'vol_20']],
    labels=['Low Vol\n(Predicted)', 'High Vol\n(Predicted)'],
    patch_artist=True,
    boxprops=dict(facecolor=COLORS['low'], alpha=0.6),
    medianprops=dict(color='black', lw=2),
)
axes[1].set_title('Rolling Volatility by Predicted Regime', fontweight='bold')
axes[1].set_ylabel('20-day Rolling Volatility')

plt.tight_layout()
plt.show()

print('\nDescriptive Stats by Regime:')
print(results.groupby('pred_regime')[['return', 'vol_20']]
      .agg(['mean', 'std', 'min', 'max']).round(5))


# ────────────────────────────────────────────────────────────
# CELL 20 — Regime Transition Matrix
# ────────────────────────────────────────────────────────────
transitions = pd.crosstab(
    results['pred_regime'].shift(1).map({0: 'Low', 1: 'High'}),
    results['pred_regime'].map({0: 'Low', 1: 'High'}),
    rownames=['From'],
    colnames=['To']
)
transitions_pct = transitions.div(transitions.sum(axis=1), axis=0) * 100

fig, ax = plt.subplots(figsize=(6, 4))
sns.heatmap(transitions_pct, annot=True, fmt='.1f', cmap='Blues',
            linewidths=1, ax=ax, cbar_kws={'label': '%'})
ax.set_title('Regime Transition Matrix (%)', fontweight='bold')
plt.tight_layout()
plt.show()

print('\nRegime Transition Matrix (%):')
print(transitions_pct.to_string())


# ────────────────────────────────────────────────────────────
# CELL 21 — Walk-Forward Validation (5 Folds)
# ────────────────────────────────────────────────────────────
def walk_forward_backtest(X, y, dates, n_folds=5, trans_cost=0.001):
    fold_size  = len(X) // (n_folds + 1)
    wf_results = []

    for fold in range(n_folds):
        train_end  = fold_size * (fold + 1)
        test_start = train_end
        test_end   = test_start + fold_size
        if test_end > len(X):
            break

        X_tr, y_tr = X[:train_end],          y[:train_end]
        X_te, y_te = X[test_start:test_end], y[test_start:test_end]
        d_te       = dates[test_start:test_end]

        # Quick-train classifier for this fold
        enc_f = LSTMEncoder(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, DROPOUT).to(DEVICE)
        cls_f = RegimeClassifier(enc_f, HIDDEN_SIZE, DROPOUT).to(DEVICE)
        opt_f = optim.AdamW(cls_f.parameters(), lr=LR_FINETUNE)
        crit  = nn.BCEWithLogitsLoss()

        ds_f = SequenceDataset(X_tr.astype(np.float32), y_tr.astype(np.float32))
        dl_f = DataLoader(ds_f, batch_size=BATCH_SIZE, shuffle=False)

        cls_f.train()
        for _ in range(10):
            for Xb, yb in dl_f:
                Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
                opt_f.zero_grad()
                loss = crit(cls_f(Xb), yb)
                loss.backward()
                opt_f.step()

        cls_f.eval()
        with torch.no_grad():
            Xt    = torch.tensor(X_te.astype(np.float32)).to(DEVICE)
            probs = torch.sigmoid(cls_f(Xt)).cpu().numpy()
        preds = (probs > 0.5).astype(int)

        ret_arr = data.loc[d_te, 'return'].values
        mom10   = data.loc[d_te, 'momentum_10'].values
        signal  = (mom10 > 0).astype(float)
        size    = np.where(preds == 1, 0.5, 1.0)
        pos     = signal * size
        tc      = np.abs(np.diff(np.concatenate([[0], pos]))) * trans_cost
        s_ret   = np.roll(pos, 1) * ret_arr - tc
        s_ret[0] = 0.0
        m_ret   = np.roll(signal, 1) * ret_arr
        m_ret[0] = 0.0

        def sharpe(r):
            return r.mean() / (r.std() + 1e-8) * np.sqrt(252)

        wf_results.append({
            'fold':          fold + 1,
            'start':         d_te[0].strftime('%Y-%m'),
            'end':           d_te[-1].strftime('%Y-%m'),
            'strat_sharpe':  sharpe(pd.Series(s_ret)),
            'mom_sharpe':    sharpe(pd.Series(m_ret)),
            'strat_return':  (1 + pd.Series(s_ret)).prod() - 1,
            'mom_return':    (1 + pd.Series(m_ret)).prod() - 1,
            'accuracy':      (preds == y_te).mean(),
        })
        print(f'  Fold {fold+1}: {d_te[0].date()} → {d_te[-1].date()} | '
              f'Strat Sharpe={wf_results[-1]["strat_sharpe"]:.3f} | '
              f'Acc={wf_results[-1]["accuracy"]:.3f}')

    return pd.DataFrame(wf_results)


print('Running walk-forward validation...')
wf_df = walk_forward_backtest(X_all, y_all, data.index[SEQ_LEN:], n_folds=5)

print('\n' + '='*65)
print('                WALK-FORWARD RESULTS')
print('='*65)
print(wf_df[['fold', 'start', 'end', 'strat_sharpe', 'mom_sharpe',
             'strat_return', 'mom_return', 'accuracy']].to_string(index=False))
print('='*65)
print(f'Mean Strat Sharpe : {wf_df["strat_sharpe"].mean():.3f}')
print(f'Mean Mom   Sharpe : {wf_df["mom_sharpe"].mean():.3f}')


# ────────────────────────────────────────────────────────────
# CELL 22 — Walk-Forward Bar Charts
# ────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
x = np.arange(len(wf_df))
w = 0.35

axes[0].bar(x - w/2, wf_df['strat_sharpe'], w, label='Regime-Aware',
            color=COLORS['low'],    alpha=0.85)
axes[0].bar(x + w/2, wf_df['mom_sharpe'],   w, label='Momentum',
            color=COLORS['accent'], alpha=0.85)
axes[0].axhline(0, color='black', lw=0.8)
axes[0].set_title('Sharpe Ratio per Fold', fontweight='bold')
axes[0].set_xticks(x); axes[0].set_xticklabels([f'Fold {i+1}' for i in x])
axes[0].set_ylabel('Sharpe Ratio'); axes[0].legend()

axes[1].bar(x - w/2, wf_df['strat_return'] * 100, w, label='Regime-Aware',
            color=COLORS['low'],    alpha=0.85)
axes[1].bar(x + w/2, wf_df['mom_return']   * 100, w, label='Momentum',
            color=COLORS['accent'], alpha=0.85)
axes[1].axhline(0, color='black', lw=0.8)
axes[1].set_title('Total Return per Fold (%)', fontweight='bold')
axes[1].set_xticks(x); axes[1].set_xticklabels([f'Fold {i+1}' for i in x])
axes[1].set_ylabel('Total Return (%)'); axes[1].legend()

plt.tight_layout()
plt.show()


# ────────────────────────────────────────────────────────────
# CELL 23 — Save All Artifacts
# ────────────────────────────────────────────────────────────
torch.save({
    'encoder_state':    pretrained_encoder.state_dict(),
    'classifier_state': classifier.state_dict(),
    'config': {
        'input_size':   INPUT_SIZE,
        'hidden_size':  HIDDEN_SIZE,
        'num_layers':   NUM_LAYERS,
        'dropout':      DROPOUT,
        'seq_len':      SEQ_LEN,
        'feature_cols': FEATURE_COLS,
        'ticker':       TICKER,
    }
}, 'regime_model_full.pt')

results.to_csv('backtest_results.csv')
wf_df.to_csv('walkforward_results.csv', index=False)

print('✅ All artifacts saved:')
print('   📦 regime_model_full.pt')
print('   📊 backtest_results.csv')
print('   📊 walkforward_results.csv')
print('   🖼  backtest_results.png')


# ────────────────────────────────────────────────────────────
# CELL 24 — Live Inference: Predict Today's Regime
# ────────────────────────────────────────────────────────────
import datetime

def predict_current_regime(ticker=TICKER, seq_len=SEQ_LEN):
    """Download latest data and predict the current volatility regime."""
    end   = datetime.date.today().strftime('%Y-%m-%d')
    start = (datetime.date.today() - datetime.timedelta(days=365)).strftime('%Y-%m-%d')

    recent = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    recent.columns = [c.lower() for c in recent.columns]
    recent = build_features(recent)

    if len(recent) < seq_len:
        print(f'⚠️  Not enough data ({len(recent)} days < {seq_len} required)')
        return None

    latest_seq = scaler.transform(recent[FEATURE_COLS].values[-seq_len:])
    X_live     = torch.tensor(latest_seq[np.newaxis], dtype=torch.float32).to(DEVICE)

    classifier.eval()
    with torch.no_grad():
        prob = classifier.predict_proba(X_live).item()

    regime   = 'HIGH 🔴' if prob > 0.5 else 'LOW 🟢'
    today_vol = recent['vol_20'].iloc[-1]
    today_rsi = recent['rsi'].iloc[-1]
    pos_size  = 0.50 if prob > 0.5 else 1.00

    print('\n' + '='*48)
    print(f'  📅 Date            : {recent.index[-1].date()}')
    print(f'  📈 Ticker          : {ticker}')
    print(f'  📊 20d Volatility  : {today_vol:.5f}')
    print(f'  📉 RSI             : {today_rsi:.2f}')
    print(f'  🎯 Regime          : {regime}')
    print(f'  🔢 Prob (High Vol) : {prob:.4f}')
    print(f'  💰 Position Size   : {pos_size*100:.0f}%')
    print('='*48)
    return prob

predict_current_regime(TICKER)
