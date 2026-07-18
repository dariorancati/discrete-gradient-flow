"""
Direct matrix-exponential baseline for graph density propagation.

V in R^n and beta > 0 are optimised directly by minimising the sum of
Hellinger distances between the matrix-exponential-propagated density and
observed snapshots.  No geodesic solver is needed.

Rate matrix (satisfies detailed balance w.r.t. pi[i] ~ exp(-beta*V[i])):
    Q[i,j] = K[i,j] * exp( beta * (V[i] - V[j]) / 2 )    i != j
    Q[i,i] = -sum_{j!=i} Q[i,j]

Propagation:
    rho(t) = exp(Q^T * t) @ rho(0)

Three training modes:
  default            fixed CTMC matexp (one Q for all time)
  --density-dependent  FP Euler: Q re-evaluated from model's own propagated rho
  --frozen-q         Q frozen at observed rho_t at each interval (Appendix D)

Usage:
    python training/matexp_baseline.py \\
        --data-folder data/gastrulation/bio/val \\
        --epochs 500 --lr 0.02

    python training/matexp_baseline.py \\
        --dataset-root data/synthetic/ \\
        --out-csv results/matexp.csv --out-json results/matexp.json
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch


def build_Q(V, log_beta, K):
    beta  = log_beta.exp()
    dV    = V.unsqueeze(1) - V.unsqueeze(0)
    n     = K.shape[0]
    mask  = 1.0 - torch.eye(n, dtype=K.dtype, device=K.device)
    Q_off = K * mask * torch.exp(0.5 * beta * dV)
    return Q_off - torch.diag(Q_off.sum(dim=1))


def propagate(Q, rho0, t):
    P   = torch.linalg.matrix_exp(Q.T * t)
    rho = (P @ rho0).clamp_min(0.0)
    return rho / rho.sum().clamp_min(1e-16)


def hellinger_sq(p, q, eps=1e-15):
    fidelity = (p.clamp_min(eps) * q.clamp_min(eps)).sqrt().sum()
    return (1.0 - fidelity).clamp_min(0.0)


def hellinger_dist(p, q, eps=1e-15):
    return hellinger_sq(p, q, eps).sqrt()


def tv_dist(p, q):
    return 0.5 * (p - q).abs().sum()


def _logmean(a, b, eps=1e-8):
    la = a.clamp_min(eps).log()
    lb = b.clamp_min(eps).log()
    diff_log = la - lb
    safe = diff_log.abs() > 1e-8
    theta = torch.where(
        safe,
        (a - b) / diff_log.where(safe, torch.ones_like(diff_log)),
        0.5 * (a + b),
    )
    return theta.clamp_min(0.0)


def _fp_flux(V, log_beta, K, rho, eps=1e-8):
    beta  = log_beta.exp()
    rho_c = rho.clamp_min(eps)
    theta = _logmean(rho_c.unsqueeze(1), rho_c.unsqueeze(0), eps)
    psi   = V + beta * rho_c.log()
    drive = psi.unsqueeze(0) - psi.unsqueeze(1)
    return (K * theta * drive).sum(dim=1)


def fp_propagate(V, log_beta, K, rho0, t_start, t_end, n_steps=20, eps=1e-8):
    dt  = (t_end - t_start) / n_steps
    rho = rho0
    for _ in range(n_steps):
        rho = (rho + dt * _fp_flux(V, log_beta, K, rho, eps)).clamp_min(0.0)
        rho = rho / rho.sum().clamp_min(1e-16)
    return rho


def _build_Q_frozen(V, log_beta, K, rho_obs, eps=1e-8):
    beta  = log_beta.exp()
    rho_c = rho_obs.detach().clamp_min(eps)
    theta = _logmean(rho_c.unsqueeze(1), rho_c.unsqueeze(0), eps)
    psi   = V + beta * rho_c.log()
    drive = (psi.unsqueeze(0) - psi.unsqueeze(1)).clamp_min(0.0)
    n     = K.shape[0]
    mask  = 1.0 - torch.eye(n, dtype=K.dtype, device=K.device)
    Q_off = K * mask * (theta / rho_c.unsqueeze(1)) * drive
    return Q_off - torch.diag(Q_off.sum(dim=1))


def load_folder(folder, use_rho_gt=True):
    meta = {}
    for candidate in (folder, folder / 'val'):
        meta_path = candidate / 'metadata.json'
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            folder = candidate
            break

    K_raw = meta.get('K')
    if K_raw is None:
        raise ValueError(f"No K matrix in metadata.json at {folder}")
    K = torch.as_tensor(K_raw, dtype=torch.float64)
    n = K.shape[0]

    rho_seq = None
    if use_rho_gt:
        for name in ('rho_gt_seq.pt', 'rho_gt_seq.pth'):
            p = folder / name
            if p.exists():
                rho_seq = torch.load(str(p), map_location='cpu', weights_only=False).to(torch.float64)
                break
        if rho_seq is None:
            p = folder / 'rho_gt_seq.npy'
            if p.exists():
                rho_seq = torch.as_tensor(np.load(str(p)), dtype=torch.float64)

    if rho_seq is None:
        for name in ('samples_tm.pt', 'samples_tm.pth'):
            p = folder / name
            if p.exists():
                samples_tm = torch.load(str(p), map_location='cpu', weights_only=False)
                break
        else:
            p = folder / 'samples_tm.npy'
            samples_tm = torch.as_tensor(np.load(str(p))) if p.exists() else None
        if samples_tm is None:
            raise ValueError(f"No density or sample data found in {folder}")
        T_s, M = samples_tm.shape
        smoothing = 1e-8
        rho_list = []
        for t in range(T_s):
            counts = torch.bincount(samples_tm[t].long(), minlength=n).double()
            rho_list.append((counts + smoothing) / (M + n * smoothing))
        rho_seq = torch.stack(rho_list)

    row_sums = rho_seq.sum(dim=1, keepdim=True).clamp_min(1e-16)
    rho_seq  = rho_seq / row_sums

    T  = rho_seq.shape[0]
    t0 = float(meta.get('t0', 0.0))
    t1 = float(meta.get('t1', 1.0))
    times = torch.linspace(t0, t1, T, dtype=torch.float64)

    return K, rho_seq, times, meta


def train_matexp(K, rho_seq, times, device='cpu', epochs=1000, lr=0.02,
                 beta0=1.0, subsample=1, no_progress=False,
                 density_dependent=False, fp_steps=20, frozen_q=False):
    K   = K.to(device)
    n   = K.shape[0]

    idx       = list(range(0, len(times), subsample))
    rho_sub   = rho_seq[idx].to(device)
    times_sub = times[idx].tolist()
    T_sub     = len(idx)

    V        = torch.zeros(n, dtype=torch.float64, device=device, requires_grad=True)
    log_beta = torch.tensor(float(np.log(max(beta0, 1e-8))),
                            dtype=torch.float64, device=device, requires_grad=True)

    opt        = torch.optim.Adam([V, log_beta], lr=lr)
    final_loss = float('nan')
    log_every  = max(1, epochs // 10)
    mode_str   = 'frozen-Q' if frozen_q else ('FP-Euler' if density_dependent else 'matexp')

    for ep in range(epochs):
        opt.zero_grad()
        loss = torch.zeros(1, dtype=torch.float64, device=device)

        if frozen_q:
            for k in range(1, T_sub):
                dt       = times_sub[k] - times_sub[k - 1]
                Q        = _build_Q_frozen(V, log_beta, K, rho_sub[k - 1])
                P        = torch.linalg.matrix_exp(Q.T * dt)
                rho_pred = (P @ rho_sub[k - 1]).clamp_min(0.0)
                rho_pred = rho_pred / rho_pred.sum().clamp_min(1e-16)
                loss     = loss + hellinger_sq(rho_pred, rho_sub[k])
        elif density_dependent:
            rho_cur = rho_sub[0]
            for k in range(1, T_sub):
                rho_cur = fp_propagate(V, log_beta, K, rho_cur,
                                       times_sub[k - 1], times_sub[k], n_steps=fp_steps)
                loss = loss + hellinger_sq(rho_cur, rho_sub[k])
        else:
            Q      = build_Q(V, log_beta, K)
            t0_val = times_sub[0]
            rho0   = rho_sub[0]
            for k in range(1, T_sub):
                dt       = times_sub[k] - t0_val
                rho_pred = propagate(Q, rho0, dt)
                loss     = loss + hellinger_sq(rho_pred, rho_sub[k])

        loss = loss / (T_sub - 1)
        loss.backward()
        opt.step()
        final_loss = float(loss.item())
        if not no_progress and (ep % log_every == 0 or ep == epochs - 1):
            print(f"    [{mode_str}] epoch {ep:>5d}  "
                  f"H²={final_loss:.4f}  beta={float(log_beta.exp()):.4f}")

    return V.detach().cpu(), float(log_beta.detach().cpu().exp().item()), final_loss


def evaluate(V, beta, K, rho_seq, times, meta, subsample=1):
    n        = K.shape[0]
    log_beta = torch.tensor(float(np.log(max(beta, 1e-9))), dtype=torch.float64)
    Q        = build_Q(V, log_beta, K)

    idx       = list(range(0, len(times), subsample))
    rho_sub   = rho_seq[idx]
    times_sub = times[idx].tolist()
    t0_val    = times_sub[0]
    rho0      = rho_sub[0]

    hellinger_vals, tv_vals = [], []
    with torch.no_grad():
        for k in range(1, len(idx)):
            dt       = times_sub[k] - t0_val
            rho_pred = propagate(Q, rho0, dt)
            hellinger_vals.append(float(hellinger_dist(rho_pred, rho_sub[k]).item()))
            tv_vals.append(float(tv_dist(rho_pred, rho_sub[k]).item()))

    result = {
        'n':              n,
        'beta_pred':      beta,
        'Hellinger_mean': float(np.mean(hellinger_vals)) if hellinger_vals else None,
        'TV_mean':        float(np.mean(tv_vals))        if tv_vals else None,
    }

    V_gt_raw    = meta.get('V')
    beta_gt_raw = meta.get('beta')
    if V_gt_raw is not None and beta_gt_raw is not None:
        V_gt    = torch.as_tensor(V_gt_raw, dtype=torch.float64)
        beta_gt = float(beta_gt_raw)

        gradV_pred = V.unsqueeze(1)    - V.unsqueeze(0)
        gradV_gt   = V_gt.unsqueeze(1) - V_gt.unsqueeze(0)

        diff         = gradV_pred - gradV_gt
        abs_l2       = float(torch.linalg.vector_norm(diff.flatten(), ord=2).item())
        gt_norm      = float(torch.linalg.vector_norm(gradV_gt.flatten(), ord=2).item())
        gradV_rel_l2 = abs_l2 / (gt_norm + 1e-12)
        beta_rel_err = abs(beta - beta_gt) / (abs(beta_gt) + 1e-12)

        result.update({
            'beta_gt':      beta_gt,
            'gradV_rel_l2': gradV_rel_l2,
            'beta_rel_err': beta_rel_err,
        })

    return result


def run_one(folder, args):
    try:
        K, rho_seq, times, meta = load_folder(folder, use_rho_gt=not args.no_rho_gt)
    except Exception as e:
        return {'folder': str(folder), 'error': f'load: {e}'}

    try:
        V, beta, final_loss = train_matexp(
            K, rho_seq, times,
            device=args.device,
            epochs=args.epochs,
            lr=args.lr,
            beta0=args.beta0,
            subsample=args.subsample,
            no_progress=args.no_progress,
            density_dependent=args.density_dependent,
            fp_steps=args.fp_steps,
            frozen_q=args.frozen_q,
        )
    except Exception as e:
        return {'folder': str(folder), 'error': f'train: {e}'}

    try:
        metrics = evaluate(V, beta, K, rho_seq, times, meta, subsample=args.subsample)
    except Exception as e:
        return {'folder': str(folder), 'error': f'eval: {e}'}

    metrics['folder']     = str(folder)
    metrics['final_loss'] = final_loss
    parts = folder.parts
    for i, p in enumerate(parts):
        if p.startswith('graphsize_'):
            try:
                metrics['graphsize'] = int(p.split('_')[1])
            except ValueError:
                pass
        if i > 0 and parts[i] in ('val', 'train'):
            metrics['kind'] = parts[i - 1]
    return metrics


def build_parser():
    p = argparse.ArgumentParser(
        description='Matrix-exponential baseline: fit V and beta via exp(Q^T t) @ rho(0).',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--data-folder',  type=str,
                     help='Single data folder containing metadata.json + density snapshots')
    src.add_argument('--dataset-root', type=str,
                     help='Dataset root; searches recursively for metadata.json folders')

    p.add_argument('--epochs',             type=int,   default=1000)
    p.add_argument('--lr',                 type=float, default=0.02)
    p.add_argument('--beta0',              type=float, default=1.0)
    p.add_argument('--subsample',          type=int,   default=1)
    p.add_argument('--device',             type=str,   default='cpu')
    p.add_argument('--frozen-q',           action='store_true', default=False,
                   help='Freeze Q at observed rho_t per interval (Appendix D)')
    p.add_argument('--density-dependent',  action='store_true', default=False,
                   help='FP Euler: Q re-evaluated from propagated rho')
    p.add_argument('--fp-steps',           type=int,   default=20)
    p.add_argument('--no-rho-gt',          action='store_true', default=False)
    p.add_argument('--no-progress',        action='store_true', default=False)
    p.add_argument('--out-csv',            type=str,   default=None)
    p.add_argument('--out-json',           type=str,   default=None)
    return p


def main():
    args = build_parser().parse_args()

    if args.data_folder:
        folders = [Path(args.data_folder).expanduser()]
    else:
        root    = Path(args.dataset_root).expanduser()
        folders = sorted(p.parent for p in root.rglob('metadata.json'))
        if not folders:
            print(f'[ERROR] No metadata.json found under {root}', file=sys.stderr)
            sys.exit(1)

    print(f'Found {len(folders)} data folder(s).\n')

    results = []
    for folder in folders:
        print(f'  {folder} ...', flush=True)
        rec = run_one(folder, args)
        results.append(rec)
        if 'error' in rec:
            print(f'    ERROR: {rec["error"]}')
        else:
            print(f'    Hellinger={rec.get("Hellinger_mean", "N/A")}  '
                  f'beta_rel={rec.get("beta_rel_err", "N/A")}  '
                  f'gradV_rel={rec.get("gradV_rel_l2", "N/A")}')

    valid   = [r for r in results if 'error' not in r]
    skipped = [r for r in results if 'error' in r]
    print(f'\nSummary: {len(valid)} evaluated, {len(skipped)} failed.')
    for r in skipped:
        print(f'  FAILED {r["folder"]}: {r.get("error", "?")}')

    if args.out_json:
        out = Path(args.out_json).expanduser()
        with open(out, 'w') as f:
            json.dump(results, f, indent=2)
        print(f'\nSaved JSON → {out}')

    if args.out_csv and valid:
        out  = Path(args.out_csv).expanduser()
        keys = list(valid[0].keys())
        with open(out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
            w.writeheader()
            w.writerows(valid)
        print(f'Saved CSV  → {out}')


if __name__ == '__main__':
    main()
