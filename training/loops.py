import torch
import torch.nn as nn
from tqdm import trange


def _sample_pairs(dataset, batch_size, use_rho_gt, gen):
    T, n = len(dataset), dataset.n
    if gen.device.type != "cpu":
        gen = torch.Generator(device="cpu").manual_seed(
            int(torch.randint(2**31 - 1, (1,), device="cpu").item()))
    t_idx = torch.randint(T, (batch_size,), generator=gen, device="cpu")
    x_idx = torch.empty(batch_size, dtype=torch.long)
    v_rows = torch.empty(batch_size, n, dtype=dataset.v_mat_seq.dtype)
    log_rho_rows = torch.empty_like(v_rows)

    for b in range(batch_size):
        t = int(t_idx[b])
        samples_t = dataset.samples_tm[t]
        j = torch.randint(samples_t.numel(), (1,), generator=gen, device="cpu").item()
        x = int(samples_t[j])
        x_idx[b] = x
        snap = dataset[t]
        v_rows[b] = snap["v_mat"][x]
        log_rho_rows[b] = snap["logrho_gt"] if (use_rho_gt and "logrho_gt" in snap) else snap["logrho_hat"]

    return t_idx, x_idx, v_rows, log_rho_rows, n


def train_one_epoch_v2(model, dataset, optimizer, *, device="cpu", batch_size=64,
                        steps_per_epoch=1000, use_rho_gt=False, grad_clip=None,
                        seed=0, show_progress=True):
    model.train()
    mse = nn.MSELoss()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    total_loss = 0.0
    it = trange(steps_per_epoch, desc="[TRAIN]", leave=False, disable=not show_progress)
    for _ in it:
        t_idx, x_idx, v_rows, log_rho_rows, _ = _sample_pairs(dataset, batch_size, use_rho_gt, gen)
        t_idx = t_idx.to(device)
        x_idx = x_idx.to(device)
        v_rows = v_rows.to(device)
        log_rho = log_rho_rows.to(device)

        optimizer.zero_grad(set_to_none=True)
        gradV_pred, beta_pred = model(x_idx, t_idx)
        B = x_idx.shape[0]
        log_rho_x = log_rho[torch.arange(B, device=device), x_idx].unsqueeze(1)
        pred_rows = gradV_pred + beta_pred * (log_rho - log_rho_x)
        loss = mse(pred_rows, v_rows)
        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += float(loss.item())
        it.set_postfix(loss=loss.item())
    return total_loss / max(steps_per_epoch, 1)


@torch.no_grad()
def evaluate_v2(model, dataset, *, device="cpu", batch_size=64, steps=200,
                use_rho_gt=False, seed=0, show_progress=True):
    model.eval()
    mse = nn.MSELoss()
    gen = torch.Generator(device="cpu").manual_seed(seed + 1234)
    total = 0.0
    it = trange(steps, desc="[EVAL]", leave=False, disable=not show_progress)
    for _ in it:
        t_idx, x_idx, v_rows, log_rho_rows, _ = _sample_pairs(dataset, batch_size, use_rho_gt, gen)
        t_idx = t_idx.to(device)
        x_idx = x_idx.to(device)
        v_rows = v_rows.to(device)
        log_rho = log_rho_rows.to(device)
        gradV_pred, beta_pred = model(x_idx, t_idx)
        B = x_idx.shape[0]
        log_rho_x = log_rho[torch.arange(B, device=device), x_idx].unsqueeze(1)
        pred_rows = gradV_pred + beta_pred * (log_rho - log_rho_x)
        total += float(mse(pred_rows, v_rows).item())
        it.set_postfix(loss=total)
    return total / max(steps, 1)
