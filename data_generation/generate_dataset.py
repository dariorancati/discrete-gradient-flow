import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import numpy as np
import torch
from torchdiffeq import odeint

from data_generation.graph_generator import make_planar_geometric_markov


def _log_mean(a, b, eps=1e-16):
    a = torch.clamp(a, min=eps)
    b = torch.clamp(b, min=eps)
    denom = torch.log(a) - torch.log(b)
    return torch.where(denom.abs() > 1e-12, (a - b) / denom, a)


def _fp_rhs(K, p, V, beta, eps=1e-16):
    p = torch.clamp(p, min=eps)
    G = beta * torch.log(p) + V
    DeltaG = G.unsqueeze(1) - G.unsqueeze(0)
    theta = _log_mean(p.unsqueeze(1), p.unsqueeze(0), eps=eps)
    flux = K * theta * DeltaG
    return flux.sum(dim=1)


class FPCompact(torch.nn.Module):
    def __init__(self, K, V, beta):
        super().__init__()
        self.K = K
        self.V = V
        self.beta = float(beta)

    def forward(self, t, p):
        return _fp_rhs(self.K, p, self.V, self.beta)


def _project(p, pi, eps=1e-7):
    p = torch.clamp(p, min=eps).to(pi.dtype)
    return p / (torch.dot(p, pi) + 1e-16)


def _solve_cqp(M, A, c, precond_eps=1e-12):
    dtype = torch.float64
    M = 0.5 * (M + M.T).to(dtype)
    A = A.to(dtype)
    c = c.to(dtype)
    L_M = torch.linalg.cholesky(M + precond_eps * torch.eye(M.shape[0], dtype=dtype))
    Y = torch.cholesky_solve(A.T, L_M, upper=False)
    S = A @ Y
    S = 0.5 * (S + S.T) + precond_eps * torch.eye(S.shape[0], dtype=dtype)
    L_S = torch.linalg.cholesky(S)
    lam = torch.cholesky_solve((-2.0 * c).unsqueeze(-1), L_S, upper=False).squeeze(-1)
    return -0.5 * (Y @ lam)


def _geodesic_step(K, pi, rho, drho, pin=0, eps=1e-6, precond_eps=1e-2):
    n = pi.shape[0]
    K = K.double(); pi = pi.double(); rho = rho.double(); drho = drho.double()
    theta = _log_mean(rho.unsqueeze(1), rho.unsqueeze(0), eps=eps)
    Z = K * theta
    W = Z * pi.reshape(n, 1)
    D = torch.diag(W.sum(dim=1)) + precond_eps * torch.eye(n, dtype=torch.float64)
    M_mat = D - W
    Abase = Z - torch.diag(Z.sum(dim=1))
    e = torch.zeros(n, dtype=torch.float64)
    e[pin] = 1.0
    A_mat = torch.vstack([Abase, e.unsqueeze(0)])
    c_vec = torch.hstack([drho, torch.zeros(1, dtype=torch.float64)])
    psi = _solve_cqp(M_mat, A_mat, c_vec, precond_eps=precond_eps)
    return psi.unsqueeze(0) - psi.unsqueeze(1)


def generate_dataset(K_np, pi_np, V_np, p0_np, beta, T, t0, t1, N_samples, device="cpu"):
    K = torch.from_numpy(K_np).double().to(device)
    pi = torch.from_numpy(pi_np).double().to(device)
    V = torch.from_numpy(V_np).double().to(device)
    p0 = torch.from_numpy(p0_np).double().to(device)

    solver = FPCompact(K, V, beta)
    times = torch.linspace(t0, t1, T, device=device, dtype=torch.float64)
    traj = odeint(solver, p0, times, method="euler")

    samples_list, vectors_list, rho_list = [], [], []
    dt = (t1 - t0) / T

    for tau in range(T - 1):
        rho = _project(traj[tau].double(), pi.double(), 1e-7)
        rho_p = _project(traj[tau + 1].double(), pi.double(), 1e-7)
        drho = (rho - rho_p) / dt
        psi_diff = _geodesic_step(K, pi, rho, drho, pin=0, eps=1e-6, precond_eps=1e-3)
        if N_samples > 0:
            samples_t = torch.multinomial(pi * rho, N_samples, replacement=True)
            samples_list.append(samples_t.cpu())
        vectors_list.append(psi_diff.cpu())
        rho_list.append(rho.cpu())

    return (
        torch.stack(samples_list, dim=0) if samples_list else None,
        torch.stack(vectors_list, dim=0),
        torch.stack(rho_list, dim=0),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--beta", type=float, default=0.5)
    p.add_argument("--V_range", type=float, default=2.0)
    p.add_argument("--T", type=int, default=101)
    p.add_argument("--t0", type=float, default=0.0)
    p.add_argument("--t1", type=float, default=1.0)
    p.add_argument("--N_samples", type=int, default=5000)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--jitter", type=float, default=0.05)
    p.add_argument("--weight_sigma", type=float, default=0.25)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    K_np, pi_np = make_planar_geometric_markov(
        args.n, jitter=args.jitter, weight_sigma=args.weight_sigma, seed=args.seed
    )
    V_np = rng.uniform(-args.V_range, args.V_range, args.n).astype(float)
    p0_np = rng.uniform(0, 100.0, args.n).astype(float)
    p0_np = p0_np / np.dot(p0_np, pi_np)

    metadata = {
        "n": args.n, "K": K_np.tolist(), "pi": pi_np.tolist(),
        "p0": p0_np.tolist(), "beta": args.beta, "V": V_np.tolist(),
        "tau": (args.t1 - args.t0) / args.T,
    }

    for mode in ["train", "val"]:
        if mode == "val":
            p0_np = rng.uniform(0, 100.0, args.n).astype(float)
            p0_np = p0_np / np.dot(p0_np, pi_np)

        samples, vmats, rhos = generate_dataset(
            K_np, pi_np, V_np, p0_np, args.beta,
            args.T, args.t0, args.t1, args.N_samples, args.device
        )
        out = os.path.join(os.path.expanduser(args.output_dir), mode)
        os.makedirs(out, exist_ok=True)
        if samples is not None:
            torch.save(samples, os.path.join(out, "samples_tm.pt"))
        torch.save(vmats, os.path.join(out, "v_mat_seq.pt"))
        torch.save(rhos, os.path.join(out, "rho_gt_seq.pt"))
        with open(os.path.join(out, "metadata.json"), "w") as f:
            json.dump(metadata, f)
        print(f"[{mode}] Saved to {out}")


if __name__ == "__main__":
    main()
