import torch
import torch.nn as nn
import torch.nn.functional as F


def pgd_attack(
    model: nn.Module,
    emb: torch.Tensor,
    y: torch.Tensor,
    eps: float = 0.02,
    alpha: float = 0.005,
    steps: int = 10,
) -> torch.Tensor:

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


def deepfool_attack(
    model: nn.Module,
    emb: torch.Tensor,
    y: torch.Tensor,
    max_iter: int = 20,
    overshoot: float = 0.02,
) -> torch.Tensor:
    
    model.eval()
    emb_adv = emb.clone().detach()
    num_classes = 4

    for i in range(emb.size(0)):
        x0 = emb[i : i + 1].clone().detach()
        x = x0.clone().detach()
        orig_label = model.forward_emb(x0).argmax(dim=1).item()

        if orig_label != y[i].item():
            continue  # Skip samples already misclassified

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
            x = torch.clamp(x0 + (1.0 + overshoot) * r_total, 0.0, 1.0).detach()

        emb_adv[i] = x

    return emb_adv


def ddn_attack(
    model: nn.Module,
    emb: torch.Tensor,
    y: torch.Tensor,
    steps: int = 20,
    init_norm: float = 0.5,
    gamma: float = 0.05,
) -> torch.Tensor:
   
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
            grad_norm = (
                torch.norm(grad.view(batch_size, -1), p=2, dim=1)
                .view(batch_size, 1, 1)
                .clamp(min=1e-8)
            )
            r_tilde = delta + alpha * (grad / grad_norm)

            preds = logits.argmax(dim=1)
            success = preds != y

            curr_norm = torch.norm(delta.view(batch_size, -1), p=2, dim=1)
            better = success & (curr_norm < best_norm)
            best_norm[better] = curr_norm[better]
            best_adv[better] = x_adv[better]

            R = torch.where(
                success.view(batch_size, 1, 1), R * (1.0 - gamma), R * (1.0 + gamma)
            )
            r_tilde_norm = (
                torch.norm(r_tilde.view(batch_size, -1), p=2, dim=1)
                .view(batch_size, 1, 1)
                .clamp(min=1e-8)
            )
            delta = R * (r_tilde / r_tilde_norm)
            delta = torch.clamp(emb + delta, 0.0, 1.0) - emb

    return best_adv