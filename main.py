import csv
import os
import re
import urllib.request
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchattacks

from attacks import ddn_attack, deepfool_attack, pgd_attack
from defenses import (
    QuantizedDefense,
    train_adv_training,
    train_standard,
    train_trades,
)

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def prepare_data(train_limit: int = 15000, test_limit: int = 500, max_len: int = 50):
    os.makedirs("data", exist_ok=True)
    train_url = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv"
    test_url = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv"

    if not os.path.exists("data/train.csv"):
        print("Downloading AG News dataset...")
        urllib.request.urlretrieve(train_url, "data/train.csv")
        urllib.request.urlretrieve(test_url, "data/test.csv")

    def load_csv(path, limit):
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for idx, row in enumerate(csv.reader(f)):
                if idx >= limit:
                    break
                rows.append({"label": int(row[0]) - 1, "text": f"{row[1]} {row[2]}"})
        return rows

    train_data = load_csv("data/train.csv", train_limit)
    test_data = load_csv("data/test.csv", test_limit)

    def tokenize(text):
        return re.findall(r"\b\w+\b", text.lower())

    counter = Counter()
    for item in train_data:
        counter.update(tokenize(item["text"]))

    vocab = {"<pad>": 0, "<unk>": 1}
    for word, _ in counter.most_common(10000):
        vocab[word] = len(vocab)

    def encode(text):
        ids = [vocab.get(w, 1) for w in tokenize(text)[:max_len]]
        return ids + [0] * (max_len - len(ids))

    def collate_fn(batch):
        x = torch.tensor([encode(b["text"]) for b in batch], dtype=torch.long)
        y = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return x.to(device), y.to(device)

    train_loader = DataLoader(train_data, batch_size=128, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_data, batch_size=128, shuffle=False, collate_fn=collate_fn)
    return train_loader, test_loader, len(vocab)


def evaluate(model: nn.Module, test_loader: DataLoader, attack_fn=None):
    model.eval()
    total, clean_ok, adv_ok, fooled = 0, 0, 0, 0

    for x, y in test_loader:
        emb = model.get_emb(x).detach()
        with torch.no_grad():
            pred_clean = model.forward_emb(emb).argmax(dim=1)

        mask_clean = pred_clean == y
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


def main():
    print(f"Running on device: {device}")
    train_loader, test_loader, vocab_size = prepare_data()

    print("1. Training Standard (Undefended) model...")
    model_std = train_standard(train_loader, vocab_size, device)

    print("2. Training Defense 1: PGD-AT model...")
    model_at = train_adv_training(train_loader, vocab_size, device)

    print("3. Training Defense 2: TRADES model...")
    model_trades = train_trades(train_loader, vocab_size, device)

    model_quant = QuantizedDefense(model_std, levels=8).to(device)

    models_dict = {
        "Undefended (Standard)": model_std,
        "Defense 1: PGD-AT": model_at,
        "Defense 2: TRADES": model_trades,
        "Defense 3: Input Quantization": model_quant,
    }

    attacks_dict = {
        "PGD": lambda m, e, y: pgd_attack(m, e, y, eps=0.02, alpha=0.005, steps=10),
        "DeepFool": lambda m, e, y: deepfool_attack(m, e, y, max_iter=20),
        "DDN": lambda m, e, y: ddn_attack(m, e, y, steps=20, init_norm=0.5),
    }

    print("\n================ EXPERIMENTAL RESULTS ================")
    for m_name, m in models_dict.items():
        c_acc, _, _ = evaluate(m, test_loader, None)
        print(f"\nModel: {m_name} | Clean Accuracy: {c_acc:.2f}%")
        for a_name, a_fn in attacks_dict.items():
            _, r_acc, asr = evaluate(m, test_loader, a_fn)
            print(f"  - Attack {a_name:10s} -> Robust Acc: {r_acc:6.2f}% | ASR: {asr:6.2f}%")

    # Benchmark against official torchattacks implementation
    class EmbeddingWrapper(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, emb):
            return self.m.forward_emb(emb)

    wrapped = EmbeddingWrapper(model_std).eval()
    official_pgd = torchattacks.PGD(wrapped, eps=0.02, alpha=0.005, steps=10)

    _, r_ours, asr_ours = evaluate(
        model_std,
        test_loader,
        lambda m, e, y: pgd_attack(m, e, y, eps=0.02, alpha=0.005, steps=10),
    )
    _, r_off, asr_off = evaluate(
        model_std, test_loader, lambda m, e, y: official_pgd(e, y)
    )

    print("\n================ PGD BENCHMARK ================")
    print(f"Custom Implementation -> Robust Acc: {r_ours:.2f}% | ASR: {asr_ours:.2f}%")
    print(f"Official torchattacks -> Robust Acc: {r_off:.2f}% | ASR: {asr_off:.2f}%")


if __name__ == "__main__":
    main()