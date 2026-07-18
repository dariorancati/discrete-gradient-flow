import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torchdiffeq import odeint

from models.network import EnergyNetwork
from models.dataset import GraphFlowSamplesDataset
from training.loops import train_one_epoch_v2, evaluate_v2
from training.dynamics import simulate_model_on_grid

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float64


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _log_mean(a, b, eps=1e-16):
    a = torch.clamp(a, min=eps)
    b = torch.clamp(b, min=eps)
    den = torch.log(a) - torch.log(b)
    return torch.where(den.abs() > 1e-12, (a - b) / den, a)


def _solve_cqp(M, A, c, precond_eps=1e-3):
    dtype = DTYPE
    M = 0.5 * (M + M.T).to(dtype) + precond_eps * torch.eye(M.shape[0], dtype=dtype, device=M.device)
    A = A.to(dtype); c = c.to(dtype)
    L_M = torch.linalg.cholesky(M)
    Y = torch.cholesky_solve(A.T, L_M, upper=False)
    S = A @ Y
    S = 0.5 * (S + S.T) + precond_eps * torch.eye(S.shape[0], dtype=dtype, device=M.device)
    L_S = torch.linalg.cholesky(S)
    lam = torch.cholesky_solve((-2.0 * c).unsqueeze(-1), L_S, upper=False).squeeze(-1)
    return -0.5 * (Y @ lam)


def _geodesic_step(K, pi, rho, drho, pin=0, eps=1e-6, precond_eps=1e-2):
    n = pi.shape[0]
    device = K.device
    K = K.double(); pi = pi.double(); rho = rho.double(); drho = drho.double()
    theta = _log_mean(rho.unsqueeze(1), rho.unsqueeze(0), eps=eps)
    Z = K * theta
    W = Z * pi.reshape(n, 1)
    D = torch.diag(W.sum(dim=1)) + precond_eps * torch.eye(n, dtype=DTYPE, device=device)
    M_mat = D - W
    Abase = Z - torch.diag(Z.sum(dim=1))
    e = torch.zeros(n, dtype=DTYPE, device=device); e[pin] = 1.0
    A_mat = torch.vstack([Abase, e.unsqueeze(0)])
    c_vec = torch.hstack([drho, torch.zeros(1, dtype=DTYPE, device=device)])
    psi = _solve_cqp(M_mat, A_mat, c_vec, precond_eps=precond_eps)
    return psi.unsqueeze(0) - psi.unsqueeze(1)


def _project(p, pi, eps=1e-7):
    p = torch.clamp(p, min=eps).to(pi.dtype)
    return p / (torch.dot(p, pi) + 1e-16)


def _min_mass(traj, pi):
    pi64 = pi.to(traj.dtype)
    mins = []
    for k in range(traj.shape[0]):
        p = _project(traj[k], pi64)
        mu = p * pi64
        if not torch.isfinite(mu).all():
            return float("-inf")
        mins.append(mu.min().item())
    return float(min(mins)) if mins else float("-inf")


class FPCompact(torch.nn.Module):
    def __init__(self, K, pi, V, beta):
        super().__init__()
        self.register_buffer("K", K.to(DEVICE, DTYPE))
        self.register_buffer("pi", pi.to(DEVICE, DTYPE))
        self.register_buffer("V", torch.as_tensor(V, device=DEVICE, dtype=DTYPE))
        self.beta = float(beta)

    def forward(self, t, p):
        K, pi, V = self.K, self.pi, self.V
        p = torch.clamp(p.to(DTYPE), min=1e-3)
        s = torch.dot(p, pi)
        p = p / (s + 1e-16)
        g = self.beta * p
        dV = V.unsqueeze(1) - V.unsqueeze(0)
        pot = K * dV * _log_mean(p.unsqueeze(1), p.unsqueeze(0), eps=1e-3)
        return K @ g - g - pot.sum(dim=1)


def compute_geodesics(K, pi, beta, T, t0, t1, N_samples, min_mass, max_resamples,
                       seed=0, vrange=2.0, v_zero=False):
    n = K.shape[0]
    rng = np.random.default_rng(seed)
    for attempt in range(1, max_resamples + 1):
        V_np = np.zeros(n) if v_zero else rng.uniform(-vrange, vrange, n).astype(float)
        V = torch.as_tensor(V_np, device=DEVICE, dtype=DTYPE)
        p0_np = rng.uniform(0, 100.0, n).astype(float)
        p0_np = p0_np / np.dot(p0_np, pi.cpu().numpy())
        p0 = torch.as_tensor(p0_np, device=DEVICE, dtype=DTYPE)

        solver = FPCompact(K, pi, V, beta).to(DEVICE)
        times = torch.linspace(t0, t1, T, device=DEVICE, dtype=DTYPE)
        traj = odeint(solver, p0, times, method="euler")

        if not torch.isfinite(traj).all() or _min_mass(traj, pi) < min_mass:
            continue

        samples, vectors, rhos = [], [], []
        dt = (t1 - t0) / T
        for tau in range(T - 1):
            rho = _project(traj[tau].to(DTYPE), pi.to(DTYPE), 1e-7)
            rho_p = _project(traj[tau + 1].to(DTYPE), pi.to(DTYPE), 1e-7)
            drho = (rho - rho_p) / dt
            psi_diff = _geodesic_step(K, pi, rho, drho, pin=0, eps=1e-6, precond_eps=1e-2)
            if N_samples > 0:
                samples.append(torch.multinomial(pi * rho, N_samples, replacement=True))
            vectors.append(psi_diff)
            rhos.append(rho)

        return {
            "samples_tm": torch.stack(samples) if samples else None,
            "v_mat_seq": torch.stack(vectors),
            "rho_gt_seq": torch.stack(rhos),
            "V": V, "attempt": attempt, "times": times,
        }

    raise RuntimeError(f"Failed after {max_resamples} attempts.")


def build_dataset(geos, K_meta, pi_meta, beta):
    samples_tm = geos["samples_tm"].cpu()
    v_mat_seq = geos["v_mat_seq"].cpu()
    rho_gt_seq = geos["rho_gt_seq"].cpu() if geos["rho_gt_seq"] is not None else None
    n = int(v_mat_seq.shape[1])
    meta = {"K": K_meta.cpu().tolist(), "pi": pi_meta.cpu().tolist(), "beta": beta, "V": geos["V"].cpu().tolist()}
    ds = GraphFlowSamplesDataset(samples_tm, v_mat_seq, n, rho_gt_seq=rho_gt_seq,
                                  smoothing=1e-8, dtype=torch.float64, metadata=meta)
    k = max(1, int(math.floor(ds.T * 0.8)))
    ds_tr = GraphFlowSamplesDataset(ds.samples_tm[:k], ds.v_mat_seq[:k], ds.n,
                                    rho_gt_seq=ds.rho_gt_seq[:k] if ds.rho_gt_seq is not None else None,
                                    smoothing=ds.smoothing, dtype=ds.dtype, metadata=meta)
    ds_va = GraphFlowSamplesDataset(ds.samples_tm[k:], ds.v_mat_seq[k:], ds.n,
                                    rho_gt_seq=ds.rho_gt_seq[k:] if ds.rho_gt_seq is not None else None,
                                    smoothing=ds.smoothing, dtype=ds.dtype, metadata=meta)
    return ds_tr, ds_va


def train_model(geos, K_meta, pi_meta, beta, *, epochs, lr, weight_decay, batch_size,
                steps_per_epoch, val_steps, use_rho_gt, embedding_dim, hidden_dim,
                device, seed, no_progress):
    ds_tr, ds_va = build_dataset(geos, K_meta, pi_meta, beta)
    model = EnergyNetwork(ds_tr.n, embedding_dim=embedding_dim, hidden_dim=hidden_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_val = float("inf")
    for epoch in range(1, epochs + 1):
        tr = train_one_epoch_v2(model, ds_tr, opt, device=device, batch_size=batch_size,
                                 steps_per_epoch=steps_per_epoch, use_rho_gt=use_rho_gt,
                                 grad_clip=1.0, seed=seed + epoch, show_progress=not no_progress)
        va = evaluate_v2(model, ds_va, device=device, batch_size=batch_size,
                          steps=val_steps, use_rho_gt=use_rho_gt,
                          seed=seed + epoch, show_progress=not no_progress)
        best_val = min(best_val, va)
    return model, best_val


def forecast_check(model, K, pi, samples_tm, T, t0, t1, peak_prob, peak_frac, peak_time_upper=1.0):
    dtype = DTYPE
    times = torch.linspace(t0, t1, T, dtype=dtype, device=DEVICE)
    initial_states = samples_tm[0].to(torch.long)
    S = simulate_model_on_grid(model, K, pi, None, times, initial_states,
                               eval_point="left", dtype=dtype, seed=None, gt_prob=False)
    n = K.size(0)
    peaked, cand = 0, [t for t in range(1, min(T, samples_tm.shape[0]))
                       if float(times[t].item()) <= peak_time_upper]
    tvs = []
    for t in cand:
        p_gt = torch.bincount(samples_tm[t].long(), minlength=n).to(dtype) / samples_tm[t].shape[0]
        p_fc = torch.bincount(S[t].long(), minlength=n).to(dtype) / S[t].shape[0]
        tvs.append(float(0.5 * (p_gt - p_fc).abs().sum()))
        if float(p_fc.max()) >= peak_prob:
            peaked += 1
    frac = peaked / max(len(cand), 1)
    passed = frac < peak_frac
    return passed, {"TV_mean": sum(tvs) / max(len(tvs), 1), "frac_peaked": frac}


def list_graph_files(graph_base, kind, size):
    folder = Path(graph_base) / kind / f"graphsize_{size:03d}"
    files = sorted(folder.glob("*.pt"))
    if not files:
        raise FileNotFoundError(f"No .pt files in {folder}")
    return files


def run_config(kind, size, beta, N, files, out_root, T, t0, t1, min_mass, max_attempts,
               inner_resamples, epochs, lr, weight_decay, batch_size, steps_per_epoch,
               val_steps, use_rho_gt, embedding_dim, hidden_dim, device_str, seed, no_progress,
               peak_prob, peak_frac, peak_time_upper, vrange=2.0, v_zero=False):
    rng = random.Random(seed + hash((kind, size, beta, N)) % (2 ** 31 - 1))
    for attempt in range(max_attempts):
        graph_path = files[rng.randrange(len(files))]
        try:
            loaded = torch.load(str(graph_path), map_location=DEVICE, weights_only=False)
            if isinstance(loaded, (list, tuple)):
                K, pi = loaded[0], loaded[1]
            elif isinstance(loaded, dict):
                K, pi = loaded["K"], loaded["pi"]
            else:
                K, pi, *_ = loaded
        except Exception as e:
            print(f"  [WARN] {graph_path}: {e}")
            continue
        K = K.to(DEVICE, DTYPE); pi = pi.to(DEVICE, DTYPE)
        try:
            geos = compute_geodesics(K, pi, beta, T, t0, t1, N, min_mass, inner_resamples,
                                      seed=seed + attempt, vrange=vrange, v_zero=v_zero)
        except Exception as e:
            print(f"  [attempt {attempt+1}] geodesic failure: {e}")
            continue

        model, best_val = train_model(geos, K, pi, beta, epochs=epochs, lr=lr,
                                       weight_decay=weight_decay, batch_size=batch_size,
                                       steps_per_epoch=steps_per_epoch, val_steps=val_steps,
                                       use_rho_gt=use_rho_gt, embedding_dim=embedding_dim,
                                       hidden_dim=hidden_dim, device=device_str, seed=seed,
                                       no_progress=no_progress)

        with torch.no_grad():
            gradV_pred, beta_pred = model.get_potential()
            gradV_pred = gradV_pred.cpu().double()
            beta_pred_val = float(beta_pred.item())
        V_gt = geos["V"].cpu().double()
        gradV_gt = V_gt.unsqueeze(1) - V_gt.unsqueeze(0)
        abs_l2 = torch.linalg.vector_norm((gradV_pred - gradV_gt).flatten(), ord=2).item()
        gt_norm = torch.linalg.vector_norm(gradV_gt.flatten(), ord=2).item()
        vbeta = {
            "gradV_rel_l2": abs_l2 / (gt_norm + 1e-12),
            "beta_rel_err": abs(beta_pred_val - beta) / (abs(beta) + 1e-12),
            "beta_pred": beta_pred_val, "beta_gt": beta,
        }

        if geos["samples_tm"] is None:
            continue
        passed, fmetrics = forecast_check(model, K, pi, geos["samples_tm"], T=T, t0=t0, t1=t1,
                                          peak_prob=peak_prob, peak_frac=peak_frac,
                                          peak_time_upper=peak_time_upper)
        if passed:
            stem = graph_path.stem
            workdir = (Path(out_root) / kind / f"graphsize_{size:03d}" / stem
                       / f"beta{int(beta*100):03d}_samples{N}")
            workdir.mkdir(parents=True, exist_ok=True)
            (workdir / "vbeta_metrics.json").write_text(json.dumps(vbeta, indent=2))
            (workdir / "forecast_metrics.json").write_text(json.dumps(fmetrics, indent=2))
            torch.save({"model_state_dict": model.state_dict(), "n": K.shape[0],
                        "V_gt": geos["V"].cpu().tolist(), "beta_gt": beta,
                        "embedding_dim": embedding_dim, "hidden_dim": hidden_dim},
                       workdir / "model.pt")
            print(f"  PASS  {kind}/n={size}/beta={beta}/N={N}  ({stem})")
            return True
        print(f"  FAIL  {stem}  peaked={fmetrics['frac_peaked']:.2f}")
    print(f"  GAVE UP  {kind}/n={size}/beta={beta}/N={N}")
    return False


def main():
    mini = argparse.ArgumentParser(add_help=False)
    mini.add_argument("-f", "--config", type=str, default=None)
    known, _ = mini.parse_known_args()

    ap = argparse.ArgumentParser(parents=[mini])
    ap.add_argument("--graph_base", type=str)
    ap.add_argument("--out_root", type=str)
    ap.add_argument("--kinds", nargs="+")
    ap.add_argument("--sizes", nargs="+", type=int)
    ap.add_argument("--betas", nargs="+", type=float)
    ap.add_argument("--sample_sizes", nargs="+", type=int)
    ap.add_argument("--T", type=int, default=101)
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=1.0)
    ap.add_argument("--min_mass_threshold", type=float, default=0.0)
    ap.add_argument("--max_attempts", type=int, default=20)
    ap.add_argument("--inner_resamples", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-6)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--steps_per_epoch", type=int, default=2000)
    ap.add_argument("--val_steps", type=int, default=400)
    ap.add_argument("--use_rho_gt", action="store_true", default=False)
    ap.add_argument("--embedding_dim", type=int, default=64)
    ap.add_argument("--hidden_dim", type=int, default=64)
    ap.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_progress", action="store_true", default=False)
    ap.add_argument("--peak_prob", type=float, default=0.95)
    ap.add_argument("--peak_frac", type=float, default=0.20)
    ap.add_argument("--peak_time_upper", type=float, default=1.0)
    ap.add_argument("--v_range", type=float, default=2.0)
    ap.add_argument("--v_zero", action="store_true", default=False)

    if known.config:
        with open(known.config) as fh:
            cfg = yaml.safe_load(fh) or {}
        ap.set_defaults(**cfg)

    args = ap.parse_args()
    seed_all(args.seed)

    graph_base = os.path.expanduser(args.graph_base)
    out_root = os.path.expanduser(args.out_root)

    for kind in args.kinds:
        for size in args.sizes:
            files = list_graph_files(graph_base, kind, size)
            for beta in args.betas:
                for N in args.sample_sizes:
                    run_config(kind, size, beta, N, files, out_root,
                               T=args.T, t0=args.t0, t1=args.t1,
                               min_mass=args.min_mass_threshold,
                               max_attempts=args.max_attempts,
                               inner_resamples=args.inner_resamples,
                               epochs=args.epochs, lr=args.lr,
                               weight_decay=args.weight_decay,
                               batch_size=args.batch_size,
                               steps_per_epoch=args.steps_per_epoch,
                               val_steps=args.val_steps,
                               use_rho_gt=args.use_rho_gt,
                               embedding_dim=args.embedding_dim,
                               hidden_dim=args.hidden_dim,
                               device_str=args.device, seed=args.seed,
                               no_progress=args.no_progress,
                               peak_prob=args.peak_prob,
                               peak_frac=args.peak_frac,
                               peak_time_upper=args.peak_time_upper,
                               vrange=args.v_range,
                               v_zero=args.v_zero)


if __name__ == "__main__":
    main()
