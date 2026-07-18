import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import numpy as np
import torch

LINEAGE_EDGES = [
    ("Epiblast", "Primitive Streak"), ("Epiblast", "Rostral neurectoderm"),
    ("Epiblast", "Surface ectoderm"), ("Epiblast", "Caudal epiblast"),
    ("Epiblast", "Visceral endoderm"), ("Epiblast", "PGC"),
    ("Primitive Streak", "Nascent mesoderm"), ("Primitive Streak", "Anterior Primitive Streak"),
    ("Primitive Streak", "Caudal epiblast"), ("Primitive Streak", "PGC"),
    ("Anterior Primitive Streak", "Def. endoderm"), ("Anterior Primitive Streak", "Notochord"),
    ("Def. endoderm", "Gut"),
    ("Nascent mesoderm", "Mixed mesoderm"), ("Nascent mesoderm", "Caudal Mesoderm"),
    ("Mixed mesoderm", "Paraxial mesoderm"), ("Mixed mesoderm", "Intermediate mesoderm"),
    ("Mixed mesoderm", "Pharyngeal mesoderm"), ("Mixed mesoderm", "Caudal Mesoderm"),
    ("Mixed mesoderm", "Cardiomyocytes"), ("Mixed mesoderm", "Allantois"),
    ("Mixed mesoderm", "Haematoendothelial progenitors"), ("Mixed mesoderm", "Mesenchyme"),
    ("Paraxial mesoderm", "Somitic mesoderm"), ("Paraxial mesoderm", "Mesenchyme"),
    ("Haematoendothelial progenitors", "Endothelium"),
    ("Haematoendothelial progenitors", "Blood progenitors 1"),
    ("Blood progenitors 1", "Blood progenitors 2"), ("Blood progenitors 2", "Erythroid1"),
    ("Erythroid1", "Erythroid2"), ("Erythroid2", "Erythroid3"),
    ("Rostral neurectoderm", "Forebrain/Midbrain/Hindbrain"),
    ("Rostral neurectoderm", "Spinal cord"), ("Rostral neurectoderm", "Neural crest"),
    ("Rostral neurectoderm", "Caudal neurectoderm"),
    ("Spinal cord", "Caudal neurectoderm"), ("Spinal cord", "Neural crest"),
    ("Caudal epiblast", "Caudal neurectoderm"), ("Caudal epiblast", "Caudal Mesoderm"),
    ("Caudal epiblast", "NMP"),
    ("NMP", "Spinal cord"), ("NMP", "Paraxial mesoderm"),
    ("Visceral endoderm", "Parietal endoderm"), ("Visceral endoderm", "Gut"),
    ("Visceral endoderm", "ExE endoderm"), ("ExE endoderm", "Parietal endoderm"),
    ("ExE ectoderm", "ExE mesoderm"), ("ExE mesoderm", "Allantois"),
]

SELF_LOOP_WEIGHT = 1.0


def _log_mean(a, b, eps=1e-16):
    a = torch.clamp(a, min=eps); b = torch.clamp(b, min=eps)
    denom = torch.log(a) - torch.log(b)
    return torch.where(denom.abs() > 1e-12, (a - b) / denom, a)


def _solve_cqp(M, A, c, precond_eps=1e-12):
    dtype = torch.float64
    M = 0.5 * (M + M.T).to(dtype); A = A.to(dtype); c = c.to(dtype)
    L_M = torch.linalg.cholesky(M)
    Y = torch.cholesky_solve(A.T, L_M, upper=False)
    S = 0.5 * (A @ Y + (A @ Y).T) + precond_eps * torch.eye(A.shape[0], dtype=dtype)
    L_S = torch.linalg.cholesky(S)
    lam = torch.cholesky_solve((-2.0 * c).unsqueeze(-1), L_S, upper=False).squeeze(-1)
    x_star = -0.5 * (Y @ lam)
    return x_star, lam, {"primal_res_norm": torch.linalg.norm(A @ x_star - c).item()}


def wk_solver_gastrulation(K, pi, rho_t, rho_t1, dt, *, rho_clip=0.0, use_midpoint=False,
                               soft_lambda=0.0, use_log_ratio_fallback=True, auto_pin=True,
                               pin=0, eps=1e-16, precond_eps=1e-3):
    n = K.shape[0]
    K = K.double(); pi = pi.double(); rho_t = rho_t.double(); rho_t1 = rho_t1.double()
    dev = K.device
    pin_node = int(pi.argmax().item()) if auto_pin else pin

    if rho_clip > 0.0:
        rho_t = rho_t.clamp(min=rho_clip)
        rho_t1 = rho_t1.clamp(min=rho_clip)

    drho = (rho_t - rho_t1) / dt
    rho_for_theta = 0.5 * (rho_t + rho_t1) if use_midpoint else rho_t
    theta = _log_mean(rho_for_theta.unsqueeze(1), rho_for_theta.unsqueeze(0), eps=eps)
    Z = K * theta
    W = Z * pi.reshape(n, 1)
    D = torch.diag(W.sum(dim=1)) + precond_eps * torch.eye(n, dtype=torch.float64, device=dev)
    M_mat = D - W
    Abase = Z - torch.diag(Z.sum(dim=1))
    info = {"pin_node": pin_node}
    psi = None

    if soft_lambda > 0.0:
        keep = [i for i in range(n) if i != pin_node]
        keep_t = torch.tensor(keep, dtype=torch.long, device=dev)
        M_red = M_mat[keep_t][:, keep_t]
        Abase_red = Abase[:, keep_t]
        lhs = (M_red + soft_lambda * (Abase_red.T @ Abase_red)
               + precond_eps * torch.eye(n - 1, dtype=torch.float64, device=dev))
        rhs = soft_lambda * (Abase_red.T @ drho)
        try:
            L = torch.linalg.cholesky(0.5 * (lhs + lhs.T))
            psi_red = torch.cholesky_solve(rhs.unsqueeze(-1), L, upper=False).squeeze(-1)
            psi = torch.zeros(n, dtype=torch.float64, device=dev)
            psi[keep_t] = psi_red
            info["solver"] = "soft"
        except Exception as e:
            info["solver"] = "soft_failed"; info["error"] = str(e)
    else:
        e = torch.zeros(n, dtype=torch.float64, device=dev); e[pin_node] = 1.0
        A_mat = torch.vstack([Abase, e.unsqueeze(0)])
        c_vec = torch.hstack([drho, torch.zeros(1, dtype=torch.float64, device=dev)])
        try:
            psi, _, kkt_info = _solve_cqp(M_mat, A_mat, c_vec, precond_eps=precond_eps)
            info.update(kkt_info); info["solver"] = "hard"
        except Exception as e:
            info["solver"] = "hard_failed"; info["error"] = str(e)

    if psi is None:
        if use_log_ratio_fallback:
            lr = torch.log(rho_t1 + eps) - torch.log(rho_t + eps)
            psi_diff = (lr.unsqueeze(0) - lr.unsqueeze(1)) * (K > 0).double()
            info["solver"] = "log_ratio_fallback"
        else:
            psi_diff = torch.zeros(n, n, dtype=torch.float64, device=dev)
            info["solver"] = "zero_fallback"
        return psi_diff, info

    return psi.unsqueeze(0) - psi.unsqueeze(1), info


def _stationary(K):
    w, v = np.linalg.eig(K.T)
    i = np.argmin(np.abs(w - 1.0))
    pi = np.real(v[:, i]); pi = np.maximum(pi, 0); pi = pi / pi.sum()
    return pi


def build_biological_kernel(celltypes, self_loop_weight=SELF_LOOP_WEIGHT):
    n = len(celltypes)
    ct_idx = {ct: i for i, ct in enumerate(celltypes)}
    W = np.zeros((n, n), dtype=np.float64)
    np.fill_diagonal(W, self_loop_weight)
    for src, dst in LINEAGE_EDGES:
        i = ct_idx.get(src); j = ct_idx.get(dst)
        if i is not None and j is not None:
            W[i, j] += 1.0; W[j, i] += 1.0
    W += 1e-2
    K = W / W.sum(axis=1, keepdims=True)
    return K, _stationary(K)


def build_knn_kernel(knn_adj, self_loop_weight=SELF_LOOP_WEIGHT):
    n = knn_adj.shape[0]
    W = knn_adj.copy().astype(np.float64)
    np.fill_diagonal(W, W.diagonal() + self_loop_weight * W.max())
    row_sums = W.sum(axis=1, keepdims=True)
    zero_rows = (row_sums.ravel() == 0)
    if zero_rows.any():
        row_sums[zero_rows] = 1.0
        for i in np.where(zero_rows)[0]:
            W[i, :] = 0.0; W[i, i] = 1.0
    K = W / row_sums
    return K, _stationary(K)


def prob_to_pi_density(prob, pi, eps=1e-8):
    rho = (prob + eps) / (pi + eps)
    rho = rho / float(np.dot(rho, pi))
    return rho


def compute_v_mat_seq(K_np, pi_np, distributions, times, eps=1e-6, precond_eps=1e-3,
                       device="cpu", solver_kwargs=None):
    T = distributions.shape[0] - 1
    n = distributions.shape[1]
    K_t = torch.tensor(K_np, dtype=torch.float64, device=device)
    pi_t = torch.tensor(pi_np, dtype=torch.float64, device=device)
    v_mat_list, rho_list = [], []

    for t in range(T):
        rho_t = torch.tensor(prob_to_pi_density(distributions[t], pi_np, eps=eps),
                              dtype=torch.float64, device=device)
        rho_t1 = torch.tensor(prob_to_pi_density(distributions[t + 1], pi_np, eps=eps),
                               dtype=torch.float64, device=device)
        dt = 1.0 / T

        if solver_kwargs is not None:
            psi_diff, info = wk_solver_gastrulation(K_t, pi_t, rho_t, rho_t1, dt,
                                                       eps=eps, precond_eps=precond_eps,
                                                       **solver_kwargs)
        else:
            drho = (rho_t - rho_t1) / dt
            try:
                n_ = K_t.shape[0]
                theta = _log_mean(rho_t.unsqueeze(1), rho_t.unsqueeze(0), eps=eps)
                Z = K_t * theta
                W = Z * pi_t.reshape(n_, 1)
                D = torch.diag(W.sum(dim=1)) + precond_eps * torch.eye(n_, dtype=torch.float64, device=device)
                M_mat = D - W
                Abase = Z - torch.diag(Z.sum(dim=1))
                e = torch.zeros(n_, dtype=torch.float64, device=device); e[0] = 1.0
                A_mat = torch.vstack([Abase, e.unsqueeze(0)])
                c_vec = torch.hstack([drho, torch.zeros(1, dtype=torch.float64, device=device)])
                psi, _, _ = _solve_cqp(M_mat, A_mat, c_vec, precond_eps=precond_eps)
                psi_diff = psi.unsqueeze(0) - psi.unsqueeze(1)
                info = {"solver": "hard"}
            except Exception as e_:
                psi_diff = torch.zeros(n, n, dtype=torch.float64, device=device)
                info = {"solver": "failed", "error": str(e_)}

        v_mat_list.append(psi_diff.cpu().numpy())
        rho_list.append(rho_t.cpu().numpy())
        print(f"  interval {t}: solver={info.get('solver','?')}")

    return (np.stack(v_mat_list).astype(np.float64),
            np.stack(rho_list).astype(np.float64))


def sample_from_distributions(distributions, T, M, rng):
    n = distributions.shape[1]
    samples = np.zeros((T, M), dtype=np.int64)
    for t in range(T):
        samples[t] = rng.choice(n, size=M, replace=True, p=distributions[t])
    return samples


def save_split(out_dir, samples_tm, v_mat_seq, rho_seq, metadata):
    os.makedirs(out_dir, exist_ok=True)
    torch.save(torch.from_numpy(samples_tm), os.path.join(out_dir, "samples_tm.pt"))
    torch.save(torch.from_numpy(v_mat_seq).double(), os.path.join(out_dir, "v_mat_seq.pt"))
    torch.save(torch.from_numpy(rho_seq).double(), os.path.join(out_dir, "rho_gt_seq.pt"))
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"  Saved to {out_dir}  (T={samples_tm.shape[0]}, M={samples_tm.shape[1]}, n={v_mat_seq.shape[1]})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preproc_dir", type=str, default="data/gastrulation/preprocessed")
    p.add_argument("--out_base", type=str, default="data/gastrulation")
    p.add_argument("--kernel", type=str, default="bio", choices=["bio", "data", "both"])
    p.add_argument("--M_train", type=int, default=10000)
    p.add_argument("--M_val", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--robust_solver", action="store_true")
    p.add_argument("--rho_clip", type=float, default=1e-4)
    p.add_argument("--soft_lambda", type=float, default=0.0)
    args = p.parse_args()

    with open(os.path.join(args.preproc_dir, "cell_types.json")) as f:
        celltypes = json.load(f)
    with open(os.path.join(args.preproc_dir, "stage_list.json")) as f:
        stages = json.load(f)
    distributions = np.load(os.path.join(args.preproc_dir, "distributions.npy"))
    n = len(celltypes)
    T = len(stages) - 1
    times = np.array([float(s.replace("E", "")) for s in stages])

    kernels = {}
    if args.kernel in ("bio", "both"):
        K_bio, pi_bio = build_biological_kernel(celltypes)
        kernels["bio"] = (K_bio, pi_bio)
    if args.kernel in ("data", "both"):
        knn_path = os.path.join(args.preproc_dir, "knn_celltype_adj.npy")
        if os.path.isfile(knn_path):
            K_data, pi_data = build_knn_kernel(np.load(knn_path))
            kernels["data"] = (K_data, pi_data)

    solver_kwargs = None
    if args.robust_solver:
        solver_kwargs = dict(auto_pin=True, use_midpoint=True, rho_clip=args.rho_clip,
                             soft_lambda=args.soft_lambda, use_log_ratio_fallback=True)

    for kernel_name, (K_np, pi_np) in kernels.items():
        print(f"\n[build] kernel={kernel_name}")
        v_mat_seq, rho_seq = compute_v_mat_seq(K_np, pi_np, distributions, times,
                                                device=args.device, solver_kwargs=solver_kwargs)
        tau = float(np.mean(np.diff(times)))
        meta_base = {"n": n, "K": K_np.tolist(), "pi": pi_np.tolist(), "tau": tau,
                     "stage_times": times.tolist(), "stages": stages, "cell_types": celltypes,
                     "kernel_type": kernel_name, "smoothing": 1e-8}
        samples_train = sample_from_distributions(distributions, T, args.M_train,
                                                   np.random.default_rng(args.seed))
        samples_val = sample_from_distributions(distributions, T, args.M_val,
                                                 np.random.default_rng(args.seed + 1000))
        out = os.path.join(args.out_base, kernel_name)
        save_split(os.path.join(out, "train"), samples_train, v_mat_seq, rho_seq,
                   {**meta_base, "split": "train", "M": args.M_train})
        save_split(os.path.join(out, "val"), samples_val, v_mat_seq, rho_seq,
                   {**meta_base, "split": "val", "M": args.M_val})

    print("\n[build] Done.")


if __name__ == "__main__":
    main()
