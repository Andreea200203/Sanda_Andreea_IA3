import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from attacks import pgd_attack
from model import DocumentClassifier


def train_standard(
    train_loader: DataLoader, vocab_size: int, device: torch.device, epochs: int = 6
) -> DocumentClassifier:
  
    model = DocumentClassifier(vocab_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)

    for _ in range(epochs):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
    return model


def train_adv_training(
    train_loader: DataLoader, vocab_size: int, device: torch.device, epochs: int = 6
) -> DocumentClassifier:

    model = DocumentClassifier(vocab_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)

    for epoch in range(epochs):
        for x, y in train_loader:
            model.train()
            optimizer.zero_grad()
            if epoch < 2:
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


def train_trades(
    train_loader: DataLoader,
    vocab_size: int,
    device: torch.device,
    epochs: int = 6,
    beta: float = 1.0,
) -> DocumentClassifier:
 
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

            emb_adv = torch.clamp(
                emb_clean + 0.001 * torch.randn_like(emb_clean), 0.0, 1.0
            )
            for _ in range(5):
                emb_adv.requires_grad = True
                loss_kl = F.kl_div(
                    F.log_softmax(model.forward_emb(emb_adv), dim=1),
                    probs_clean,
                    reduction="batchmean",
                )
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
            loss_reg = F.kl_div(
                F.log_softmax(logits_adv, dim=1),
                F.softmax(logits_clean.detach(), dim=1),
                reduction="batchmean",
            )
            loss = loss_ce + beta * loss_reg
            loss.backward()
            optimizer.step()
    return model


class QuantizedDefense(nn.Module):

    def __init__(self, base_model: DocumentClassifier, levels: int = 8):
        super().__init__()
        self.base_model = base_model
        self.levels = levels

    def get_emb(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_model.get_emb(x)

    def forward_emb(self, emb: torch.Tensor) -> torch.Tensor:
        emb_q = torch.round(emb * self.levels) / self.levels
        return self.base_model.forward_emb(emb_q)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_emb(self.get_emb(x))