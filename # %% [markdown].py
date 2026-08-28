# %% [markdown]
# 
# # Explainable Cross-Script Depression-Risk Detection
# 
# **Primary proposed model:** XLM-RoBERTa-base + BiGRU + attention pooling + gated fusion  
# **Training objectives:** binary depression classification + Bangla/Banglish contrastive alignment + prediction consistency + auxiliary English mental-distress classification  
# **Essential baselines:** MuRIL, BanglishBERT+LSTM, BanglaBERT, TF-IDF+SVM
# 
# This notebook is configured for LOCAL Jupyter/VS Code execution. Keep these two files in the same folder as this notebook:
# 
# - `depression_dataset_with_banglish.xlsx`
# - `Mental Distress Dataset-original (1).csv`
# 
# The code **splits paired Bangla/Banglish rows before creating separate views**, preventing paired-view train/test leakage. It also removes ambiguous exact-text duplicates from the English auxiliary dataset.
# 

# %%
# CELL 1 — Install dependencies
# Run this cell once in your LOCAL Jupyter environment.
# For a specific CUDA-enabled PyTorch build, install the correct PyTorch
# version for your NVIDIA driver from pytorch.org first if needed.

%pip install -U transformers accelerate sentencepiece captum openpyxl scikit-learn pandas
%pip install git+https://github.com/csebuetnlp/normalizer


# %%

# CELL 2 — Imports and reproducibility
import os
import re
import gc
import math
import json
import random
import warnings
from itertools import cycle

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pack_padded_sequence

from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    log_loss,
    brier_score_loss,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")

SEED = 42

def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# %%
# CELL 3 — Locate the two datasets on your computer

# Put these two files in the SAME folder as this notebook:
#   depression_dataset_with_banglish.xlsx
#   Mental Distress Dataset-original (1).csv

BASE_DIR = os.path.dirname(os.path.abspath(os.getcwd()))
# If the notebook is opened from another working directory, use the notebook
# folder explicitly by setting BASE_DIR below if necessary.

RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

def find_file(candidates):
    roots = [
        BASE_DIR,
        os.getcwd(),
        ".",
    ]
    for root in roots:
        for name in candidates:
            p = os.path.join(root, name)
            if os.path.exists(p):
                return os.path.abspath(p)
    raise FileNotFoundError(
        "Could not find any of: " + ", ".join(candidates) +
        "\nPut the dataset files in the same folder as this notebook."
    )

BSMDD_PATH = find_file([
    "depression_dataset_with_banglish.xlsx",
])

MENTAL_DISTRESS_PATH = find_file([
    "Mental Distress Dataset-original (1).csv",
    "Mental Distress Dataset-original.csv",
])

print("Working folder:", BASE_DIR)
print("Results folder:", RESULTS_DIR)
print("BSMDD:", BSMDD_PATH)
print("MentalDistress:", MENTAL_DISTRESS_PATH)


# %%

# CELL 4 — Load and validate the exact dataset schemas

bn_df = pd.read_excel(BSMDD_PATH)
md_df = pd.read_csv(MENTAL_DISTRESS_PATH)

assert {"text", "label", "banglish_text"}.issubset(bn_df.columns), bn_df.columns.tolist()
assert {"text", "label"}.issubset(md_df.columns), md_df.columns.tolist()

print("Bangla/Banglish shape:", bn_df.shape)
print(bn_df["label"].value_counts(dropna=False).sort_index())
print()
print("MentalDistress shape:", md_df.shape)
print(md_df["label"].value_counts(dropna=False))


# %%

# CELL 5 — Clean data safely

def clean_text(x):
    x = str(x)
    x = re.sub(r"\s+", " ", x).strip()
    return x

# ---------- Primary paired dataset ----------
bn_df = bn_df[["text", "banglish_text", "label"]].copy()
bn_df["text"] = bn_df["text"].map(clean_text)
bn_df["banglish_text"] = bn_df["banglish_text"].map(clean_text)
bn_df = bn_df[
    (bn_df["text"].str.len() > 0) &
    (bn_df["banglish_text"].str.len() > 0)
].copy()
bn_df["label"] = bn_df["label"].astype(int)

assert set(bn_df["label"].unique()).issubset({0, 1})

# Check whether exact duplicate native posts ever disagree in label.
native_conflicts = bn_df.groupby("text")["label"].nunique()
assert (native_conflicts > 1).sum() == 0, \
    "Conflicting labels found for identical primary texts. Resolve before continuing."

# Keep one underlying post only; its Bangla and Banglish views remain together.
before = len(bn_df)
bn_df = bn_df.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
print(f"Primary exact-native duplicates removed: {before - len(bn_df)}")

# ---------- English auxiliary dataset ----------
md_df = md_df[["text", "label"]].dropna(subset=["text", "label"]).copy()
md_df["text"] = md_df["text"].map(clean_text)
md_df["label"] = md_df["label"].astype(str).str.strip()
md_df = md_df[md_df["text"].str.len() > 0].copy()

# Remove every exact text whose labels conflict.
label_counts_per_text = md_df.groupby("text")["label"].nunique()
conflicting_texts = set(label_counts_per_text[label_counts_per_text > 1].index)
print("Ambiguous English exact-text groups removed:", len(conflicting_texts))
md_df = md_df[~md_df["text"].isin(conflicting_texts)].copy()

# Drop remaining same-label duplicates.
before = len(md_df)
md_df = md_df.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
print(f"Remaining English duplicates removed: {before - len(md_df)}")

MD_LABELS = sorted(md_df["label"].unique().tolist())
md_label2id = {label: i for i, label in enumerate(MD_LABELS)}
md_id2label = {i: label for label, i in md_label2id.items()}
md_df["label_id"] = md_df["label"].map(md_label2id).astype(int)

print("\nPrimary shape after cleaning:", bn_df.shape)
print("Auxiliary shape after cleaning:", md_df.shape)
print("Auxiliary label map:", md_label2id)


# %%

# CELL 6 — Fixed 80/10/10 splits
# IMPORTANT: paired Bangla/Banglish views are still in the same row here.

train_bn, temp_bn = train_test_split(
    bn_df,
    test_size=0.20,
    random_state=SEED,
    stratify=bn_df["label"],
)
val_bn, test_bn = train_test_split(
    temp_bn,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_bn["label"],
)

train_md, temp_md = train_test_split(
    md_df,
    test_size=0.20,
    random_state=SEED,
    stratify=md_df["label_id"],
)
val_md, test_md = train_test_split(
    temp_md,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_md["label_id"],
)

for d in [train_bn, val_bn, test_bn, train_md, val_md, test_md]:
    d.reset_index(drop=True, inplace=True)

os.makedirs(RESULTS_DIR, exist_ok=True)

train_bn.to_csv(os.path.join(RESULTS_DIR, "primary_train.csv", index=False)
val_bn.to_csv(os.path.join(RESULTS_DIR, "primary_val.csv", index=False)
test_bn.to_csv(os.path.join(RESULTS_DIR, "primary_test.csv", index=False)
train_md.to_csv(os.path.join(RESULTS_DIR, "mental_distress_train.csv", index=False)
val_md.to_csv(os.path.join(RESULTS_DIR, "mental_distress_val.csv", index=False)
test_md.to_csv(os.path.join(RESULTS_DIR, "mental_distress_test.csv", index=False)

print("Primary:", len(train_bn), len(val_bn), len(test_bn))
print("Auxiliary:", len(train_md), len(val_md), len(test_md))
print("\nPrimary train labels:")
print(train_bn["label"].value_counts(normalize=True).sort_index())
print("\nAuxiliary train labels:")
print(train_md["label"].value_counts(normalize=True))


# %%

# CELL 7 — Configuration

XLMR_ID = "FacebookAI/xlm-roberta-base"
MURIL_ID = "google/muril-base-cased"
BANGLISHBERT_ID = "csebuetnlp/banglishbert"
BANGLABERT_ID = "csebuetnlp/banglabert"

MAX_LEN = 256
BATCH_SIZE = 4
GRAD_ACCUM = 2
EPOCHS_MAIN = 3
EPOCHS_BASELINE = 2

ENCODER_LR = 2e-5
HEAD_LR = 3e-4
BASELINE_LR = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10

LAMBDA_CONTRASTIVE = 0.10
LAMBDA_CONSISTENCY = 0.10
LAMBDA_AUX = 0.30
CONTRASTIVE_TEMP = 0.07

USE_AMP = torch.cuda.is_available()

print({
    "MAX_LEN": MAX_LEN,
    "BATCH_SIZE": BATCH_SIZE,
    "GRAD_ACCUM": GRAD_ACCUM,
    "EPOCHS_MAIN": EPOCHS_MAIN,
    "DEVICE": str(DEVICE),
})


# %%

# CELL 8 — Dataset and dynamic-padding collators

class PairDataset(Dataset):
    def __init__(self, frame):
        self.frame = frame.reset_index(drop=True)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        return {
            "bangla": row["text"],
            "banglish": row["banglish_text"],
            "label": int(row["label"]),
        }

class SingleTextDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts = list(texts)
        self.labels = list(map(int, labels))

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return {"text": self.texts[idx], "label": self.labels[idx]}

def make_pair_collate(tokenizer, preprocess_fn=None):
    if preprocess_fn is None:
        preprocess_fn = lambda x: x

    def collate(batch):
        bn_texts = [preprocess_fn(x["bangla"]) for x in batch]
        bl_texts = [preprocess_fn(x["banglish"]) for x in batch]
        labels = torch.tensor([x["label"] for x in batch], dtype=torch.long)

        bn = tokenizer(
            bn_texts,
            padding=True,
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        )
        bl = tokenizer(
            bl_texts,
            padding=True,
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        )
        return {"bn": bn, "bl": bl, "labels": labels}
    return collate

def make_single_collate(tokenizer, preprocess_fn=None):
    if preprocess_fn is None:
        preprocess_fn = lambda x: x

    def collate(batch):
        texts = [preprocess_fn(x["text"]) for x in batch]
        labels = torch.tensor([x["label"] for x in batch], dtype=torch.long)
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        )
        return {"enc": enc, "labels": labels}
    return collate

def move_encoding(enc, device=DEVICE):
    return {k: v.to(device, non_blocking=True) for k, v in enc.items()}


# %%

# CELL 9 — Metrics

def binary_metrics(y_true, y_pred, positive_score=None):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
    }

    if positive_score is not None:
        positive_score = np.asarray(positive_score)
        out["auroc"] = roc_auc_score(y_true, positive_score)
        out["auprc"] = average_precision_score(y_true, positive_score)

    return out

def multiclass_metrics(y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
    }

def pretty(metrics):
    return {k: round(float(v), 4) for k, v in metrics.items()}


# %%

# CELL 10 — Proposed model:
# XLM-R + BiGRU + attention pooling + gated fusion + two task heads

class HybridMultiTaskModel(nn.Module):
    def __init__(
        self,
        model_id=XLMR_ID,
        gru_hidden=256,
        fusion_dim=256,
        num_aux_labels=5,
        dropout=0.30,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_id)
        h = self.encoder.config.hidden_size

        self.bigru = nn.GRU(
            input_size=h,
            hidden_size=gru_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        seq_dim = 2 * gru_hidden

        self.attn_score = nn.Sequential(
            nn.Linear(seq_dim, fusion_dim),
            nn.Tanh(),
            nn.Linear(fusion_dim, 1),
        )

        self.ctx_proj = nn.Linear(h, fusion_dim)
        self.seq_proj = nn.Linear(seq_dim, fusion_dim)

        self.gate = nn.Linear(2 * fusion_dim, fusion_dim)
        self.dropout = nn.Dropout(dropout)

        self.primary_head = nn.Linear(fusion_dim, 2)
        self.aux_head = nn.Linear(fusion_dim, num_aux_labels)

    @staticmethod
    def masked_mean(x, mask):
        mask = mask.unsqueeze(-1).float()
        return (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)

    def encode(self, input_ids, attention_mask):
        out = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        token_h = out.last_hidden_state

        # Global Transformer representation
        ctx = self.masked_mean(token_h, attention_mask)

        # Explicit sequential representation
        seq_h, _ = self.bigru(token_h)

        scores = self.attn_score(seq_h).squeeze(-1)
        scores = scores.masked_fill(attention_mask == 0, -1e4)
        weights = torch.softmax(scores, dim=-1)
        seq = torch.bmm(weights.unsqueeze(1), seq_h).squeeze(1)

        ctx = torch.tanh(self.ctx_proj(ctx))
        seq = torch.tanh(self.seq_proj(seq))

        g = torch.sigmoid(self.gate(torch.cat([ctx, seq], dim=-1)))
        z = g * ctx + (1.0 - g) * seq
        z = self.dropout(z)

        return z, weights

    def forward_primary(self, input_ids, attention_mask):
        z, attn = self.encode(input_ids, attention_mask)
        return self.primary_head(z), z, attn

    def forward_aux(self, input_ids, attention_mask):
        z, attn = self.encode(input_ids, attention_mask)
        return self.aux_head(z), z, attn

    def forward_single(self, input_ids, attention_mask):
        logits, z, _ = self.forward_primary(input_ids, attention_mask)
        return logits, z


# %%

# CELL 11 — Proposed-model losses

def contrastive_loss(z1, z2, temperature=CONTRASTIVE_TEMP):
    z1 = F.normalize(z1, p=2, dim=1)
    z2 = F.normalize(z2, p=2, dim=1)

    logits = z1 @ z2.T / temperature
    targets = torch.arange(z1.size(0), device=z1.device)

    return 0.5 * (
        F.cross_entropy(logits, targets) +
        F.cross_entropy(logits.T, targets)
    )

def js_consistency_loss(logits1, logits2, eps=1e-8):
    p = torch.softmax(logits1, dim=-1).clamp_min(eps)
    q = torch.softmax(logits2, dim=-1).clamp_min(eps)
    m = 0.5 * (p + q)

    kl_pm = (p * (torch.log(p) - torch.log(m))).sum(dim=-1)
    kl_qm = (q * (torch.log(q) - torch.log(m))).sum(dim=-1)

    return 0.5 * (kl_pm + kl_qm).mean()


# %%

# CELL 12 — Main-model loaders

xlmr_tokenizer = AutoTokenizer.from_pretrained(XLMR_ID, use_fast=True)

train_pair_loader = DataLoader(
    PairDataset(train_bn),
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=make_pair_collate(xlmr_tokenizer),
    pin_memory=torch.cuda.is_available(),
)

val_pair_loader = DataLoader(
    PairDataset(val_bn),
    batch_size=BATCH_SIZE * 2,
    shuffle=False,
    collate_fn=make_pair_collate(xlmr_tokenizer),
    pin_memory=torch.cuda.is_available(),
)

test_pair_loader = DataLoader(
    PairDataset(test_bn),
    batch_size=BATCH_SIZE * 2,
    shuffle=False,
    collate_fn=make_pair_collate(xlmr_tokenizer),
    pin_memory=torch.cuda.is_available(),
)

train_aux_loader = DataLoader(
    SingleTextDataset(train_md["text"], train_md["label_id"]),
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=make_single_collate(xlmr_tokenizer),
    pin_memory=torch.cuda.is_available(),
)

val_aux_loader = DataLoader(
    SingleTextDataset(val_md["text"], val_md["label_id"]),
    batch_size=BATCH_SIZE * 2,
    shuffle=False,
    collate_fn=make_single_collate(xlmr_tokenizer),
    pin_memory=torch.cuda.is_available(),
)


# %%

# CELL 13 — Evaluation helpers for the proposed model

@torch.no_grad()
def collect_pair_predictions(model, loader, view="bn"):
    model.eval()
    ys, preds, probs, logits_all, reps = [], [], [], [], []

    for batch in loader:
        enc = move_encoding(batch[view])
        y = batch["labels"].to(DEVICE)

        logits, z = model.forward_single(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
        )
        prob = torch.softmax(logits, dim=-1)

        ys.extend(y.cpu().numpy())
        preds.extend(logits.argmax(dim=-1).cpu().numpy())
        probs.extend(prob[:, 1].cpu().numpy())
        logits_all.append(logits.cpu())
        reps.append(z.cpu())

    return {
        "y": np.asarray(ys),
        "pred": np.asarray(preds),
        "p1": np.asarray(probs),
        "logits": torch.cat(logits_all, dim=0),
        "z": torch.cat(reps, dim=0),
    }

@torch.no_grad()
def collect_aux_predictions(model, loader):
    model.eval()
    ys, preds = [], []

    for batch in loader:
        enc = move_encoding(batch["enc"])
        y = batch["labels"].to(DEVICE)

        logits, _, _ = model.forward_aux(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
        )

        ys.extend(y.cpu().numpy())
        preds.extend(logits.argmax(dim=-1).cpu().numpy())

    return np.asarray(ys), np.asarray(preds)

def evaluate_main_model(model, loader, prefix=""):
    bn = collect_pair_predictions(model, loader, "bn")
    bl = collect_pair_predictions(model, loader, "bl")

    bn_m = binary_metrics(bn["y"], bn["pred"], bn["p1"])
    bl_m = binary_metrics(bl["y"], bl["pred"], bl["p1"])

    pred_agreement = float(np.mean(bn["pred"] == bl["pred"]))
    prob_gap = float(np.mean(np.abs(bn["p1"] - bl["p1"])))
    f1_gap = abs(bn_m["macro_f1"] - bl_m["macro_f1"])

    out = {
        f"{prefix}bangla_macro_f1": bn_m["macro_f1"],
        f"{prefix}banglish_macro_f1": bl_m["macro_f1"],
        f"{prefix}f1_script_gap": f1_gap,
        f"{prefix}prediction_agreement": pred_agreement,
        f"{prefix}mean_probability_gap": prob_gap,
    }
    return bn_m, bl_m, out


# %%

# CELL 14 — Train the proposed model

seed_everything()

model = HybridMultiTaskModel(
    model_id=XLMR_ID,
    gru_hidden=256,
    fusion_dim=256,
    num_aux_labels=len(MD_LABELS),
).to(DEVICE)

# Reduce memory usage on local NVIDIA GPU.
if hasattr(model.encoder, "gradient_checkpointing_enable"):
    model.encoder.gradient_checkpointing_enable()

encoder_param_ids = {id(p) for p in model.encoder.parameters()}
encoder_params = [p for p in model.parameters() if id(p) in encoder_param_ids and p.requires_grad]
head_params = [p for p in model.parameters() if id(p) not in encoder_param_ids and p.requires_grad]

optimizer = torch.optim.AdamW(
    [
        {"params": encoder_params, "lr": ENCODER_LR},
        {"params": head_params, "lr": HEAD_LR},
    ],
    weight_decay=WEIGHT_DECAY,
)

updates_per_epoch = math.ceil(len(train_pair_loader) / GRAD_ACCUM)
total_updates = EPOCHS_MAIN * updates_per_epoch
warmup_steps = int(WARMUP_RATIO * total_updates)

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_updates,
)

scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

BEST_MAIN_PATH = os.path.join(RESULTS_DIR, "best_xlmr_bigru_multitask.pt"
best_val = -1.0

for epoch in range(1, EPOCHS_MAIN + 1):
    model.train()
    optimizer.zero_grad(set_to_none=True)

    aux_iter = cycle(train_aux_loader)
    running = {
        "total": 0.0,
        "cls": 0.0,
        "con": 0.0,
        "cons": 0.0,
        "aux": 0.0,
    }

    for step, pair_batch in enumerate(train_pair_loader, start=1):
        aux_batch = next(aux_iter)

        bn_enc = move_encoding(pair_batch["bn"])
        bl_enc = move_encoding(pair_batch["bl"])
        y = pair_batch["labels"].to(DEVICE)

        aux_enc = move_encoding(aux_batch["enc"])
        y_aux = aux_batch["labels"].to(DEVICE)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=USE_AMP,
        ):
            bn_logits, z_bn, _ = model.forward_primary(
                bn_enc["input_ids"], bn_enc["attention_mask"]
            )
            bl_logits, z_bl, _ = model.forward_primary(
                bl_enc["input_ids"], bl_enc["attention_mask"]
            )
            aux_logits, _, _ = model.forward_aux(
                aux_enc["input_ids"], aux_enc["attention_mask"]
            )

            loss_cls = 0.5 * (
                F.cross_entropy(bn_logits, y) +
                F.cross_entropy(bl_logits, y)
            )
            loss_con = contrastive_loss(z_bn, z_bl)
            loss_cons = js_consistency_loss(bn_logits, bl_logits)
            loss_aux = F.cross_entropy(aux_logits, y_aux)

            loss = (
                loss_cls
                + LAMBDA_CONTRASTIVE * loss_con
                + LAMBDA_CONSISTENCY * loss_cons
                + LAMBDA_AUX * loss_aux
            )

            scaled_loss = loss / GRAD_ACCUM

        scaler.scale(scaled_loss).backward()

        if step % GRAD_ACCUM == 0 or step == len(train_pair_loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        running["total"] += loss.item()
        running["cls"] += loss_cls.item()
        running["con"] += loss_con.item()
        running["cons"] += loss_cons.item()
        running["aux"] += loss_aux.item()

    val_bn_metrics, val_bl_metrics, val_consistency = evaluate_main_model(
        model, val_pair_loader
    )
    aux_y, aux_pred = collect_aux_predictions(model, val_aux_loader)
    aux_metrics = multiclass_metrics(aux_y, aux_pred)

    # Select checkpoint by mean validation Macro-F1 across both scripts.
    val_score = 0.5 * (
        val_bn_metrics["macro_f1"] + val_bl_metrics["macro_f1"]
    )

    print(f"\nEpoch {epoch}/{EPOCHS_MAIN}")
    print("Loss:", {k: round(v / len(train_pair_loader), 4) for k, v in running.items()})
    print("Val Bangla:", pretty(val_bn_metrics))
    print("Val Banglish:", pretty(val_bl_metrics))
    print("Val consistency:", pretty(val_consistency))
    print("Val auxiliary:", pretty(aux_metrics))

    if val_score > best_val:
        best_val = val_score
        torch.save(model.state_dict(), BEST_MAIN_PATH)
        print("Saved new best checkpoint:", BEST_MAIN_PATH)

print("\nBest mean validation Macro-F1:", round(best_val, 4))


# %%

# CELL 15 — Final proposed-model test results

model.load_state_dict(torch.load(BEST_MAIN_PATH, map_location=DEVICE))
model.eval()

test_bn_pred = collect_pair_predictions(model, test_pair_loader, "bn")
test_bl_pred = collect_pair_predictions(model, test_pair_loader, "bl")

test_bn_metrics = binary_metrics(
    test_bn_pred["y"], test_bn_pred["pred"], test_bn_pred["p1"]
)
test_bl_metrics = binary_metrics(
    test_bl_pred["y"], test_bl_pred["pred"], test_bl_pred["p1"]
)

test_agreement = np.mean(test_bn_pred["pred"] == test_bl_pred["pred"])
test_prob_gap = np.mean(np.abs(test_bn_pred["p1"] - test_bl_pred["p1"]))
test_f1_gap = abs(
    test_bn_metrics["macro_f1"] - test_bl_metrics["macro_f1"]
)

print("PROPOSED — Bangla:", pretty(test_bn_metrics))
print("PROPOSED — Banglish:", pretty(test_bl_metrics))
print("Cross-script prediction agreement:", round(float(test_agreement), 4))
print("Mean |P_Bangla - P_Banglish|:", round(float(test_prob_gap), 4))
print("Macro-F1 script gap:", round(float(test_f1_gap), 4))


# %%

# CELL 16 — Temperature scaling and calibration

class TemperatureScaler(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_temperature = nn.Parameter(torch.zeros(1))

    @property
    def temperature(self):
        return torch.exp(self.log_temperature).clamp(0.05, 10.0)

    def forward(self, logits):
        return logits / self.temperature

def fit_temperature(logits, labels):
    scaler_t = TemperatureScaler().to(DEVICE)
    logits = logits.to(DEVICE)
    labels = labels.to(DEVICE)

    optimizer_t = torch.optim.LBFGS(
        scaler_t.parameters(),
        lr=0.05,
        max_iter=50,
    )

    def closure():
        optimizer_t.zero_grad()
        loss = F.cross_entropy(scaler_t(logits), labels)
        loss.backward()
        return loss

    optimizer_t.step(closure)
    return scaler_t

def expected_calibration_error(probs, y_true, n_bins=15):
    probs = np.asarray(probs)
    y_true = np.asarray(y_true)
    confidence = probs.max(axis=1)
    pred = probs.argmax(axis=1)

    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence > lo) & (confidence <= hi)
        if mask.any():
            bin_acc = np.mean(pred[mask] == y_true[mask])
            bin_conf = np.mean(confidence[mask])
            ece += np.mean(mask) * abs(bin_acc - bin_conf)

    return float(ece)

# Fit one temperature using BOTH validation views of the shared primary task.
val_bn_pred = collect_pair_predictions(model, val_pair_loader, "bn")
val_bl_pred = collect_pair_predictions(model, val_pair_loader, "bl")

val_logits = torch.cat(
    [val_bn_pred["logits"], val_bl_pred["logits"]],
    dim=0,
)
val_labels = torch.tensor(
    np.concatenate([val_bn_pred["y"], val_bl_pred["y"]]),
    dtype=torch.long,
)

temp_scaler = fit_temperature(val_logits, val_labels)
print("Learned temperature:", float(temp_scaler.temperature.detach().cpu()))

def calibration_report(logits, y):
    with torch.no_grad():
        scaled = temp_scaler(logits.to(DEVICE))
        probs = torch.softmax(scaled, dim=-1).cpu().numpy()

    p1 = probs[:, 1]
    return {
        "ECE": expected_calibration_error(probs, y),
        "Brier": brier_score_loss(y, p1),
        "NLL": log_loss(y, probs, labels=[0, 1]),
    }

print("Calibrated Bangla:", pretty(
    calibration_report(test_bn_pred["logits"], test_bn_pred["y"])
))
print("Calibrated Banglish:", pretty(
    calibration_report(test_bl_pred["logits"], test_bl_pred["y"])
))


# %% [markdown]
# 
# ## Essential baselines
# 
# Run the following cells **after the proposed model**. Each neural baseline frees GPU memory after completion.
# 
# - **MuRIL**: trained on both Bangla and Banglish training views.
# - **BanglishBERT + LSTM**: trained on both Bangla and Banglish training views.
# - **BanglaBERT**: trained only on native Bangla, because it is the native-language baseline.
# - **TF-IDF + Linear SVM**: trained on both views.
# 
# The CSE-BUET normalizer is applied to BanglaBERT/BanglishBERT inputs.
# 

# %%

# CELL 17 — Shared baseline utilities

try:
    from normalizer import normalize as cse_normalize
except Exception as e:
    print("Could not import CSE-BUET normalizer:", e)
    cse_normalize = None

def safe_cse_normalize(text):
    text = clean_text(text)
    if cse_normalize is None:
        return text
    try:
        return cse_normalize(text)
    except Exception:
        return text

def expanded_views(frame):
    texts = pd.concat(
        [frame["text"], frame["banglish_text"]],
        ignore_index=True,
    )
    labels = pd.concat(
        [frame["label"], frame["label"]],
        ignore_index=True,
    )
    return texts.tolist(), labels.astype(int).tolist()

train_both_texts, train_both_labels = expanded_views(train_bn)
val_both_texts, val_both_labels = expanded_views(val_bn)

@torch.no_grad()
def evaluate_text_classifier(model, loader):
    model.eval()
    ys, preds, scores = [], [], []

    for batch in loader:
        enc = move_encoding(batch["enc"])
        y = batch["labels"].to(DEVICE)

        out = model(**enc)
        logits = out.logits
        prob = torch.softmax(logits, dim=-1)[:, 1]

        ys.extend(y.cpu().numpy())
        preds.extend(logits.argmax(-1).cpu().numpy())
        scores.extend(prob.cpu().numpy())

    return binary_metrics(ys, preds, scores)

def train_hf_classifier(
    model_id,
    train_texts,
    train_labels,
    val_texts,
    val_labels,
    preprocess_fn=None,
    epochs=EPOCHS_BASELINE,
    save_name="baseline.pt",
):
    seed_everything()

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        num_labels=2,
        ignore_mismatched_sizes=True,
    ).to(DEVICE)

    train_loader = DataLoader(
        SingleTextDataset(train_texts, train_labels),
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=make_single_collate(tokenizer, preprocess_fn),
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        SingleTextDataset(val_texts, val_labels),
        batch_size=BATCH_SIZE * 2,
        shuffle=False,
        collate_fn=make_single_collate(tokenizer, preprocess_fn),
        pin_memory=torch.cuda.is_available(),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=BASELINE_LR,
        weight_decay=WEIGHT_DECAY,
    )
    total_updates = epochs * math.ceil(len(train_loader) / GRAD_ACCUM)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(WARMUP_RATIO * total_updates),
        num_training_steps=total_updates,
    )

    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    best = -1.0
    save_path = os.path.join(RESULTS_DIR, save_name)

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader, start=1):
            enc = move_encoding(batch["enc"])
            y = batch["labels"].to(DEVICE)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=USE_AMP,
            ):
                logits = model(**enc).logits
                loss = F.cross_entropy(logits, y) / GRAD_ACCUM

            scaler.scale(loss).backward()

            if step % GRAD_ACCUM == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        metrics = evaluate_text_classifier(model, val_loader)
        print(f"{model_id} epoch {epoch}: {pretty(metrics)}")

        if metrics["macro_f1"] > best:
            best = metrics["macro_f1"]
            torch.save(model.state_dict(), save_path)

    model.load_state_dict(torch.load(save_path, map_location=DEVICE))
    return model, tokenizer

def make_eval_loader(texts, labels, tokenizer, preprocess_fn=None):
    return DataLoader(
        SingleTextDataset(texts, labels),
        batch_size=BATCH_SIZE * 2,
        shuffle=False,
        collate_fn=make_single_collate(tokenizer, preprocess_fn),
        pin_memory=torch.cuda.is_available(),
    )


# %%

# CELL 18 — Baseline 1: MuRIL
# Train on both paired views; report each script separately.

muril_model, muril_tok = train_hf_classifier(
    MURIL_ID,
    train_both_texts,
    train_both_labels,
    val_both_texts,
    val_both_labels,
    preprocess_fn=None,
    save_name="best_muril.pt",
)

muril_bn_loader = make_eval_loader(
    test_bn["text"], test_bn["label"], muril_tok
)
muril_bl_loader = make_eval_loader(
    test_bn["banglish_text"], test_bn["label"], muril_tok
)

muril_bn_metrics = evaluate_text_classifier(muril_model, muril_bn_loader)
muril_bl_metrics = evaluate_text_classifier(muril_model, muril_bl_loader)

print("MuRIL — Bangla:", pretty(muril_bn_metrics))
print("MuRIL — Banglish:", pretty(muril_bl_metrics))

del muril_model
gc.collect()
torch.cuda.empty_cache()


# %%

# CELL 19 — Baseline 2: BanglishBERT + LSTM

class BanglishBERTLSTM(nn.Module):
    def __init__(self, model_id=BANGLISHBERT_ID, lstm_hidden=256, dropout=0.30):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_id)
        h = self.encoder.config.hidden_size
        self.lstm = nn.LSTM(
            input_size=h,
            hidden_size=lstm_hidden,
            batch_first=True,
            bidirectional=False,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(lstm_hidden, 2)

    def forward(self, input_ids, attention_mask):
        x = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state

        lengths = attention_mask.sum(dim=1).cpu()
        packed = pack_padded_sequence(
            x,
            lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        _, (h_n, _) = self.lstm(packed)
        rep = self.dropout(h_n[-1])
        logits = self.classifier(rep)

        # Make output compatible with helper code.
        return type("Output", (), {"logits": logits})()

seed_everything()
banglish_tok = AutoTokenizer.from_pretrained(BANGLISHBERT_ID, use_fast=True)
banglish_lstm = BanglishBERTLSTM().to(DEVICE)

train_loader = DataLoader(
    SingleTextDataset(train_both_texts, train_both_labels),
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=make_single_collate(banglish_tok, safe_cse_normalize),
    pin_memory=torch.cuda.is_available(),
)
val_loader = DataLoader(
    SingleTextDataset(val_both_texts, val_both_labels),
    batch_size=BATCH_SIZE * 2,
    shuffle=False,
    collate_fn=make_single_collate(banglish_tok, safe_cse_normalize),
    pin_memory=torch.cuda.is_available(),
)

optimizer = torch.optim.AdamW(
    banglish_lstm.parameters(),
    lr=BASELINE_LR,
    weight_decay=WEIGHT_DECAY,
)
total_updates = EPOCHS_BASELINE * math.ceil(len(train_loader) / GRAD_ACCUM)
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=int(WARMUP_RATIO * total_updates),
    num_training_steps=total_updates,
)
scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

best = -1.0
path = os.path.join(RESULTS_DIR, "best_banglishbert_lstm.pt"

for epoch in range(1, EPOCHS_BASELINE + 1):
    banglish_lstm.train()
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(train_loader, start=1):
        enc = move_encoding(batch["enc"])
        y = batch["labels"].to(DEVICE)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=USE_AMP,
        ):
            logits = banglish_lstm(**enc).logits
            loss = F.cross_entropy(logits, y) / GRAD_ACCUM

        scaler.scale(loss).backward()

        if step % GRAD_ACCUM == 0 or step == len(train_loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(banglish_lstm.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

    metrics = evaluate_text_classifier(banglish_lstm, val_loader)
    print(f"BanglishBERT+LSTM epoch {epoch}: {pretty(metrics)}")

    if metrics["macro_f1"] > best:
        best = metrics["macro_f1"]
        torch.save(banglish_lstm.state_dict(), path)

banglish_lstm.load_state_dict(torch.load(path, map_location=DEVICE))

blbert_bn_loader = make_eval_loader(
    test_bn["text"], test_bn["label"], banglish_tok, safe_cse_normalize
)
blbert_bl_loader = make_eval_loader(
    test_bn["banglish_text"], test_bn["label"], banglish_tok, safe_cse_normalize
)

banglishbert_lstm_bn_metrics = evaluate_text_classifier(
    banglish_lstm, blbert_bn_loader
)
banglishbert_lstm_bl_metrics = evaluate_text_classifier(
    banglish_lstm, blbert_bl_loader
)

print("BanglishBERT+LSTM — Bangla:", pretty(banglishbert_lstm_bn_metrics))
print("BanglishBERT+LSTM — Banglish:", pretty(banglishbert_lstm_bl_metrics))

del banglish_lstm
gc.collect()
torch.cuda.empty_cache()


# %%

# CELL 20 — Baseline 3: BanglaBERT
# Native-Bangla baseline: train/evaluate on the `text` column only.

banglabert_model, banglabert_tok = train_hf_classifier(
    BANGLABERT_ID,
    train_bn["text"].tolist(),
    train_bn["label"].tolist(),
    val_bn["text"].tolist(),
    val_bn["label"].tolist(),
    preprocess_fn=safe_cse_normalize,
    save_name="best_banglabert.pt",
)

banglabert_test_loader = make_eval_loader(
    test_bn["text"],
    test_bn["label"],
    banglabert_tok,
    safe_cse_normalize,
)
banglabert_metrics = evaluate_text_classifier(
    banglabert_model,
    banglabert_test_loader,
)

print("BanglaBERT — native Bangla:", pretty(banglabert_metrics))

del banglabert_model
gc.collect()
torch.cuda.empty_cache()


# %%

# CELL 21 — Baseline 4: TF-IDF + SVM
# Train on both views; evaluate each view separately.

tfidf = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    min_df=2,
    max_features=80000,
    sublinear_tf=True,
)

X_train = tfidf.fit_transform(train_both_texts)
svm = LinearSVC(C=1.0, random_state=SEED)
svm.fit(X_train, train_both_labels)

def eval_svm(texts, labels):
    X = tfidf.transform(list(texts))
    pred = svm.predict(X)
    score = svm.decision_function(X)
    return binary_metrics(labels, pred, score)

svm_bn_metrics = eval_svm(test_bn["text"], test_bn["label"])
svm_bl_metrics = eval_svm(test_bn["banglish_text"], test_bn["label"])

print("TF-IDF+SVM — Bangla:", pretty(svm_bn_metrics))
print("TF-IDF+SVM — Banglish:", pretty(svm_bl_metrics))


# %%

# CELL 22 — Final comparison table

rows = [
    {
        "Model": "Proposed XLM-R+BiGRU+Attn+Gate",
        "Bangla Macro-F1": test_bn_metrics["macro_f1"],
        "Banglish Macro-F1": test_bl_metrics["macro_f1"],
        "Bangla AUROC": test_bn_metrics["auroc"],
        "Banglish AUROC": test_bl_metrics["auroc"],
    },
    {
        "Model": "MuRIL",
        "Bangla Macro-F1": muril_bn_metrics["macro_f1"],
        "Banglish Macro-F1": muril_bl_metrics["macro_f1"],
        "Bangla AUROC": muril_bn_metrics["auroc"],
        "Banglish AUROC": muril_bl_metrics["auroc"],
    },
    {
        "Model": "BanglishBERT+LSTM",
        "Bangla Macro-F1": banglishbert_lstm_bn_metrics["macro_f1"],
        "Banglish Macro-F1": banglishbert_lstm_bl_metrics["macro_f1"],
        "Bangla AUROC": banglishbert_lstm_bn_metrics["auroc"],
        "Banglish AUROC": banglishbert_lstm_bl_metrics["auroc"],
    },
    {
        "Model": "BanglaBERT",
        "Bangla Macro-F1": banglabert_metrics["macro_f1"],
        "Banglish Macro-F1": np.nan,
        "Bangla AUROC": banglabert_metrics["auroc"],
        "Banglish AUROC": np.nan,
    },
    {
        "Model": "TF-IDF+SVM",
        "Bangla Macro-F1": svm_bn_metrics["macro_f1"],
        "Banglish Macro-F1": svm_bl_metrics["macro_f1"],
        "Bangla AUROC": svm_bn_metrics["auroc"],
        "Banglish AUROC": svm_bl_metrics["auroc"],
    },
]

comparison = pd.DataFrame(rows)
comparison["Mean Macro-F1"] = comparison[
    ["Bangla Macro-F1", "Banglish Macro-F1"]
].mean(axis=1, skipna=True)

comparison = comparison.sort_values(
    "Mean Macro-F1",
    ascending=False,
).reset_index(drop=True)

display(comparison.round(4))
comparison.to_csv(os.path.join(RESULTS_DIR, "model_comparison.csv", index=False)


# %% [markdown]
# 
# ## Explainability with Integrated Gradients
# 
# The following cell explains predictions from the **trained proposed model**.  
# It reports signed token attributions; positive values support the selected target class and negative values oppose it.
# 

# %%

# CELL 23 — Integrated Gradients for the proposed model

from captum.attr import LayerIntegratedGradients

# If the proposed model was removed/restarted, reconstruct and reload it first.
if "model" not in globals():
    model = HybridMultiTaskModel(
        model_id=XLMR_ID,
        gru_hidden=256,
        fusion_dim=256,
        num_aux_labels=len(MD_LABELS),
    ).to(DEVICE)
    model.load_state_dict(torch.load(BEST_MAIN_PATH, map_location=DEVICE))

model.eval()

def ig_forward(input_ids, attention_mask):
    logits, _ = model.forward_single(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )
    return logits

lig = LayerIntegratedGradients(
    ig_forward,
    model.encoder.get_input_embeddings(),
)

def explain_text(text, target_class=None, top_k=15):
    enc = xlmr_tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LEN,
    )
    input_ids = enc["input_ids"].to(DEVICE)
    attention_mask = enc["attention_mask"].to(DEVICE)

    with torch.no_grad():
        logits, _ = model.forward_single(input_ids, attention_mask)
        probs = torch.softmax(logits, dim=-1)[0]
        pred = int(probs.argmax().item())

    if target_class is None:
        target_class = pred

    baseline_ids = torch.full_like(
        input_ids,
        fill_value=xlmr_tokenizer.pad_token_id,
    )

    # Preserve special tokens in the baseline.
    ids = input_ids[0].detach().cpu().tolist()
    special_mask = xlmr_tokenizer.get_special_tokens_mask(
        ids,
        already_has_special_tokens=True,
    )
    for j, is_special in enumerate(special_mask):
        if is_special:
            baseline_ids[0, j] = input_ids[0, j]

    attributions, delta = lig.attribute(
        inputs=input_ids,
        baselines=baseline_ids,
        additional_forward_args=(attention_mask,),
        target=target_class,
        return_convergence_delta=True,
    )

    token_attr = attributions.sum(dim=-1).squeeze(0).detach().cpu().numpy()
    tokens = xlmr_tokenizer.convert_ids_to_tokens(ids)

    rows = []
    for tok, score, is_special in zip(tokens, token_attr, special_mask):
        if not is_special:
            rows.append((tok, float(score)))

    result = pd.DataFrame(rows, columns=["token", "attribution"])
    result["abs_attribution"] = result["attribution"].abs()
    result = result.sort_values(
        "abs_attribution",
        ascending=False,
    ).head(top_k)

    print(
        f"Predicted class={pred}, "
        f"P(non-depression)={probs[0].item():.4f}, "
        f"P(depression)={probs[1].item():.4f}, "
        f"IG delta={float(delta.detach().cpu().flatten()[0]):.6f}"
    )
    return result[["token", "attribution"]]

# Example:
example_text = test_bn.iloc[0]["text"]
display(explain_text(example_text, target_class=1, top_k=15))


# %%

# CELL 24 — Save experiment configuration and key proposed-model results

experiment_summary = {
    "seed": SEED,
    "model_ids": {
        "proposed_backbone": XLMR_ID,
        "muril": MURIL_ID,
        "banglishbert": BANGLISHBERT_ID,
        "banglabert": BANGLABERT_ID,
    },
    "max_len": MAX_LEN,
    "batch_size": BATCH_SIZE,
    "gradient_accumulation": GRAD_ACCUM,
    "epochs_main": EPOCHS_MAIN,
    "epochs_baseline": EPOCHS_BASELINE,
    "loss_weights": {
        "contrastive": LAMBDA_CONTRASTIVE,
        "consistency": LAMBDA_CONSISTENCY,
        "auxiliary": LAMBDA_AUX,
        "contrastive_temperature": CONTRASTIVE_TEMP,
    },
    "primary_test_bangla": pretty(test_bn_metrics),
    "primary_test_banglish": pretty(test_bl_metrics),
    "cross_script_prediction_agreement": float(test_agreement),
    "cross_script_probability_gap": float(test_prob_gap),
    "cross_script_f1_gap": float(test_f1_gap),
}

with open(os.path.join(RESULTS_DIR, "experiment_summary.json", "w") as f:
    json.dump(experiment_summary, f, indent=2)

print("Saved outputs under:", RESULTS_DIR)
print(os.listdir("/content/results"))



