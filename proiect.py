import re
import csv
import urllib.request
import os
from collections import Counter
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchattacks

# Setam seed-ul pentru reproductibilitate
torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Folosim device:", device)

# ==============================================================================
# 1. PREGATIREA DATELOR (AG News - 4 clase, descarcat automat de cod)
# ==============================================================================
os.makedirs("data", exist_ok=True)
train_url = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv"
test_url = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv"

if not os.path.exists("data/train.csv"):
    print("Descarcam AG News automat...")
    urllib.request.urlretrieve(train_url, "data/train.csv")
    urllib.request.urlretrieve(test_url, "data/test.csv")
    print("Descarcare finalizata!")

def load_ag_csv(path, limit=None):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for idx, row in enumerate(reader):
            if limit and idx >= limit:
                break
            label = int(row[0]) - 1  # transformam clasele 1..4 in 0..3
            text = row[1] + " " + row[2]
            rows.append({"label": label, "text": text})
    return rows

train_data = load_ag_csv("data/train.csv", limit=15000)
test_data = load_ag_csv("data/test.csv", limit=500)

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())

counter = Counter()
for row in train_data:
    counter.update(tokenize(row["text"]))

vocab = {"<pad>": 0, "<unk>": 1}
for word, _ in counter.most_common(10000):
    vocab[word] = len(vocab)

MAX_LEN = 50

def encode(text):
    words = tokenize(text)[:MAX_LEN]
    ids = [vocab.get(w, 1) for w in words]
    ids += [0] * (MAX_LEN - len(ids))
    return ids

def collate_fn(batch):
    x = torch.tensor([encode(item["text"]) for item in batch], dtype=torch.long)
    y = torch.tensor([item["label"] for item in batch], dtype=torch.long)
    return x.to(device), y.to(device)

train_loader = DataLoader(train_data, batch_size=128, shuffle=True, collate_fn=collate_fn)
test_loader = DataLoader(test_data, batch_size=128, shuffle=False, collate_fn=collate_fn)

# ==============================================================================
# 2. MODELUL DE CLASIFICARE DOCUMENTE
# ==============================================================================
class DocumentClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, num_classes=4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.fc1 = nn.Linear(embed_dim, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def get_emb(self, x):
        return torch.sigmoid(self.embedding(x))

    def forward_emb(self, emb):
        pooled = emb.mean(dim=1)
        h = F.relu(self.fc1(pooled))
        return self.fc2(h)

    def forward(self, x):
        emb = self.get_emb(x)
        return self.forward_emb(emb)

# ==============================================================================
# 3. CELE 3 ATACURI (implementate de la zero dupa curs)
# ==============================================================================

# Atac 1: PGD (Projected Gradient Descent - norma L_inf)
def pgd_attack(model, emb, y, eps=0.02, alpha=0.005, steps=10):
    model.eval()
    emb_adv = emb.clone().detach()
    emb_adv = emb_adv + torch.empty_like(emb_adv).uniform_(-eps, eps)
    emb_adv = torch.clamp(emb_adv, 0.0, 1.0)

    for _ in range(steps):
        emb_adv.requires_grad = True
        logits = model.forward_emb(emb_adv)
        loss = F.cross_entropy(logits, y)
        loss.backward()

        with torch.no_grad():
            emb_adv = emb_adv + alpha * emb_adv.grad.sign()
            delta = torch.clamp(emb_adv - emb, -eps, eps)
            emb_adv = torch.clamp(emb + delta, 0.0, 1.0)

    return emb_adv.detach()


# Atac 2: DeepFool (norma minima L_2)
def deepfool_attack(model, emb, y, max_iter=20, overshoot=0.02):
    model.eval()
    emb_adv = emb.clone().detach()
    num_classes = 4

    for i in range(emb.size(0)):
        x0 = emb[i:i+1].clone().detach()
        x = x0.clone().detach()
        orig_label = model.forward_emb(x0).argmax(dim=1).item()

        if orig_label != y[i].item():
            continue

        r_total = torch.zeros_like(x0)

        for _ in range(max_iter):
            x.requires_grad = True
            logits = model.forward_emb(x)
            if logits.argmax(dim=1).item() != orig_label:
                break

            grad_orig = torch.autograd.grad(logits[0, orig_label], x, retain_graph=True)[0]

            min_dist = float("inf")
            best_w = None

            for j in range(num_classes):
                if j == orig_label:
                    continue
                grad_j = torch.autograd.grad(logits[0, j], x, retain_graph=True)[0]
                w_j = grad_j - grad_orig
                f_j = abs((logits[0, j] - logits[0, orig_label]).item())
                norm_w = torch.norm(w_j)

                if norm_w > 1e-8:
                    dist = f_j / norm_w.item()
                    if dist < min_dist:
                        min_dist = dist
                        best_w = w_j

            if best_w is None:
                break

            r_step = (min_dist + 1e-4) * best_w / torch.norm(best_w)
            r_total = r_total + r_step
            x = torch.clamp(x0 + (1 + overshoot) * r_total, 0.0, 1.0).detach()

        emb_adv[i] = x

    return emb_adv


# Atac 3: DDN (Decoupled Direction and Norm - norma L_2)
def ddn_attack(model, emb, y, steps=20, init_norm=0.5, gamma=0.05):
    model.eval()
    batch_size = emb.size(0)
    delta = torch.zeros_like(emb)
    R = torch.full((batch_size, 1, 1), init_norm, device=emb.device)

    best_adv = emb.clone().detach()
    best_norm = torch.full((batch_size,), float("inf"), device=emb.device)

    for step in range(steps):
        alpha = 1.0 - 0.9 * (step / steps)
        x_adv = (emb + delta).detach().requires_grad_(True)
        logits = model.forward_emb(x_adv)
        loss = F.cross_entropy(logits, y)
        loss.backward()

        with torch.no_grad():
            grad = x_adv.grad
            grad_norm = torch.norm(grad.view(batch_size, -1), p=2, dim=1).view(batch_size, 1, 1).clamp(min=1e-8)
            r_tilde = delta + alpha * (grad / grad_norm)

            preds = logits.argmax(dim=1)
            success = (preds != y)

            curr_norm = torch.norm(delta.view(batch_size, -1), p=2, dim=1)
            better = success & (curr_norm < best_norm)
            best_norm[better] = curr_norm[better]
            best_adv[better] = x_adv[better]

            R = torch.where(success.view(batch_size, 1, 1), R * (1 - gamma), R * (1 + gamma))
            r_tilde_norm = torch.norm(r_tilde.view(batch_size, -1), p=2, dim=1).view(batch_size, 1, 1).clamp(min=1e-8)
            delta = R * (r_tilde / r_tilde_norm)
            delta = torch.clamp(emb + delta, 0.0, 1.0) - emb

    return best_adv

# ==============================================================================
# 4. CELE 3 APARARI
# ==============================================================================

# Aparare 1: Adversarial Training (cu warm-up de 2 epoci)
def train_adv_training(vocab_size, epochs=6):
    model = DocumentClassifier(vocab_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)

    for epoch in range(epochs):
        for x, y in train_loader:
            model.train()
            optimizer.zero_grad()
            if epoch < 2:
                # Primele 2 epoci: warm-up curat ca embedding-urile sa invete cuvintele
                loss = F.cross_entropy(model(x), y)
            else:
                emb_clean = model.get_emb(x).detach()
                emb_adv = pgd_attack(model, emb_clean, y, eps=0.02, alpha=0.005, steps=5)
                model.train()
                loss_clean = F.cross_entropy(model.forward_emb(emb_clean), y)
                loss_adv = F.cross_entropy(model.forward_emb(emb_adv), y)
                loss = 0.5 * loss_clean + 0.5 * loss_adv
            loss.backward()
            optimizer.step()
    return model


# Aparare 2: TRADES (CrossEntropy + beta * KL Divergence, cu warm-up de 2 epoci)
def train_trades(vocab_size, epochs=6, beta=1.0):
    model = DocumentClassifier(vocab_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)

    for epoch in range(epochs):
        for x, y in train_loader:
            if epoch < 2:
                model.train()
                optimizer.zero_grad()
                loss = F.cross_entropy(model(x), y)
                loss.backward()
                optimizer.step()
                continue

            model.eval()
            emb_clean = model.get_emb(x).detach()
            probs_clean = F.softmax(model.forward_emb(emb_clean), dim=1).detach()

            emb_adv = torch.clamp(emb_clean + 0.001 * torch.randn_like(emb_clean), 0.0, 1.0)
            for _ in range(5):
                emb_adv.requires_grad = True
                loss_kl = F.kl_div(F.log_softmax(model.forward_emb(emb_adv), dim=1), probs_clean, reduction="batchmean")
                loss_kl.backward()
                with torch.no_grad():
                    emb_adv = emb_adv + 0.005 * emb_adv.grad.sign()
                    delta = torch.clamp(emb_adv - emb_clean, -0.02, 0.02)
                    emb_adv = torch.clamp(emb_clean + delta, 0.0, 1.0)

            model.train()
            optimizer.zero_grad()
            logits_clean = model.forward_emb(emb_clean)
            logits_adv = model.forward_emb(emb_adv)

            loss_ce = F.cross_entropy(logits_clean, y)
            loss_reg = F.kl_div(F.log_softmax(logits_adv, dim=1), F.softmax(logits_clean.detach(), dim=1), reduction="batchmean")
            loss = loss_ce + beta * loss_reg
            loss.backward()
            optimizer.step()
    return model


# Aparare 3: Input Quantization
class QuantizedDefense(nn.Module):
    def __init__(self, base_model, levels=8):
        super().__init__()
        self.base_model = base_model
        self.levels = levels

    def get_emb(self, x):
        return self.base_model.get_emb(x)

    def forward_emb(self, emb):
        emb_q = torch.round(emb * self.levels) / self.levels
        return self.base_model.forward_emb(emb_q)

    def forward(self, x):
        return self.forward_emb(self.get_emb(x))

# ==============================================================================
# 5. ANTRENARE SI EVALUARE
# ==============================================================================
def train_standard(vocab_size, epochs=6):
    model = DocumentClassifier(vocab_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
    return model

def evaluate(model, attack_fn=None):
    model.eval()
    total = 0
    clean_ok = 0
    adv_ok = 0
    fooled = 0

    for x, y in test_loader:
        emb = model.get_emb(x).detach()
        with torch.no_grad():
            pred_clean = model.forward_emb(emb).argmax(dim=1)

        mask_clean = (pred_clean == y)
        clean_ok += mask_clean.sum().item()
        total += y.size(0)

        if attack_fn is None:
            adv_ok += mask_clean.sum().item()
        else:
            emb_adv = attack_fn(model, emb, y)
            with torch.no_grad():
                pred_adv = model.forward_emb(emb_adv).argmax(dim=1)
            adv_ok += (pred_adv == y).sum().item()
            fooled += (mask_clean & (pred_adv != y)).sum().item()

    clean_acc = 100.0 * clean_ok / total
    robust_acc = 100.0 * adv_ok / total
    asr = 100.0 * fooled / max(clean_ok, 1)
    return clean_acc, robust_acc, asr

print("\n1. Antrenam modelul Standard (fara aparare)...")
model_std = train_standard(len(vocab))

print("2. Antrenam modelul cu Adversarial Training...")
model_at = train_adv_training(len(vocab))

print("3. Antrenam modelul cu TRADES...")
model_trades = train_trades(len(vocab))

model_quant = QuantizedDefense(model_std, levels=8).to(device)

models_dict = {
    "Fara Aparare (Standard)": model_std,
    "Aparare 1: PGD-AT": model_at,
    "Aparare 2: TRADES": model_trades,
    "Aparare 3: Input Quantization": model_quant,
}

attacks_dict = {
    "PGD": lambda m, e, y: pgd_attack(m, e, y, eps=0.02, alpha=0.005, steps=10),
    "DeepFool": lambda m, e, y: deepfool_attack(m, e, y, max_iter=20),
    "DDN": lambda m, e, y: ddn_attack(m, e, y, steps=20, init_norm=0.5),
}

print("\n================ REZULTATE FINALE ================")
for m_name, m in models_dict.items():
    c_acc, _, _ = evaluate(m, None)
    print(f"\nModel: {m_name} | Clean Accuracy: {c_acc:.2f}%")
    for a_name, a_fn in attacks_dict.items():
        _, r_acc, asr = evaluate(m, a_fn)
        print(f"  - Atac {a_name:10s} -> Robust Acc: {r_acc:6.2f}% | Attack Success Rate: {asr:6.2f}%")

# ==============================================================================
# 6. BENCHMARK VS. BIBLIOTECA OFICIALA (torchattacks)
# ==============================================================================
class WrapperModel(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
    def forward(self, emb):
        return self.m.forward_emb(emb)

wrapped = WrapperModel(model_std).eval()
official_pgd = torchattacks.PGD(wrapped, eps=0.02, alpha=0.005, steps=10)

_, r_acc_ours, asr_ours = evaluate(model_std, lambda m, e, y: pgd_attack(m, e, y, eps=0.02, alpha=0.005, steps=10))
_, r_acc_off, asr_off = evaluate(model_std, lambda m, e, y: official_pgd(e, y))

print("\n================ BENCHMARK PGD ================")
print(f"Implementarea noastra -> Robust Acc: {r_acc_ours:.2f}% | ASR: {asr_ours:.2f}%")
print(f"Biblioteca torchattacks -> Robust Acc: {r_acc_off:.2f}% | ASR: {asr_off:.2f}%")