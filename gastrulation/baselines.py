"""
Baseline comparison for gastrulation trajectory prediction.

Reports one-step and multi-step Hellinger / TV / L2 for:
  Persistence    — predict prob_t unchanged at t+1
  K random-walk  — one step of Markov chain K (graph diffusion, no potential)
  Stationary pi  — always predict the stationary distribution of K
  W_K oracle     — GT v_mat (theoretical ceiling of our method)
  Model (ours)   — trained DirectVtModel checkpoint  [optional]

Usage:
  python gastrulation/baselines.py --data data/gastrulation/bio/val
  python gastrulation/baselines.py --checkpoint experiments/gastrulation_bio/vbeta_best.pt \\
      --data data/gastrulation/bio/val --substeps 4
"""

import argparse
import sys
import os

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.dataset import GraphFlowSamplesDataset
from training.dynamics import sub_integrate, transition_matrix_from_Q
from training.metrics import hellinger_distance, tv_distance, l2_distance

DTYPE = torch.float64


def _norm(p):
    p = p.clamp_min(0)
    return p / p.sum().clamp_min(1e-16)


def _metrics(pred, gt):
    return {
        "hellinger": hellinger_distance(pred, gt),
        "tv":        tv_distance(pred, gt),
        "l2":        l2_distance(pred, gt),
    }


def _agg(per_step):
    out = {}
    for k in per_step[0].keys():
        vals = [d[k] for d in per_step]
        out[k] = {
            "mean":     round(sum(vals) / len(vals), 4),
            "max":      round(max(vals), 4),
            "min":      round(min(vals), 4),
            "per_step": [round(v, 4) for v in vals],
        }
    return out


@torch.no_grad()
def run_onestep(step_fns, rho_seq, pi, T):
    results = {name: [] for name in step_fns}
    for t in range(T - 1):
        prob_t   = _norm(rho_seq[t]   * pi)
        prob_tp1 = _norm(rho_seq[t+1] * pi)
        for name, fn in step_fns.items():
            results[name].append(_metrics(_norm(fn(prob_t, t)), prob_tp1))
    return {name: _agg(v) for name, v in results.items()}


@torch.no_grad()
def run_multistep(step_fns, rho_seq, pi, T):
    results = {name: [] for name in step_fns}
    state   = {name: _norm(rho_seq[0] * pi) for name in step_fns}
    for t in range(T - 1):
        prob_gt = _norm(rho_seq[t+1] * pi)
        for name, fn in step_fns.items():
            state[name] = _norm(fn(state[name], t))
            results[name].append(_metrics(state[name], prob_gt))
    return {name: _agg(v) for name, v in results.items()}


def print_table(title, results):
    print(f"\n{'─'*68}")
    print(f"  {title}")
    print(f"{'─'*68}")
    print(f"  {'Method':<22}  {'H mean':>8}  {'H max':>8}  {'TV mean':>8}  {'L2 mean':>8}")
    print(f"  {'─'*22}  {'─'*8}  {'─'*8}  {'─'*8}  {'─'*8}")
    for name, m in results.items():
        h  = m["hellinger"]
        tv = m["tv"]
        l2 = m["l2"]
        print(f"  {name:<22}  {h['mean']:>8.4f}  {h['max']:>8.4f}  "
              f"{tv['mean']:>8.4f}  {l2['mean']:>8.4f}")
    print(f"{'─'*68}")


def print_perstep(results, key="hellinger"):
    names = list(results.keys())
    print(f"\n  Per-step {key}:")
    print("  " + f"{'t':<4}" + "".join(f"  {n[:13]:>13}" for n in names))
    T = len(next(iter(results.values()))[key]["per_step"])
    for t in range(T):
        row = "  " + f"{t:<4}"
        for m in results.values():
            row += f"  {m[key]['per_step'][t]:>13.4f}"
        print(row)


def build_step_fns(ds, rho_seq, v_mat_seq, K, pi, dt, substeps, device, checkpoint=None):
    beta_zero = torch.tensor(0.0, dtype=DTYPE, device=device)
    K_gen  = K - torch.eye(ds.n, dtype=DTYPE, device=device)
    P_Kone = transition_matrix_from_Q(K_gen, dt)

    step_fns = {}
    step_fns["Persistence"]   = lambda prob, t: prob
    step_fns["K random-walk"] = lambda prob, t: (prob.unsqueeze(0) @ P_Kone).squeeze(0)
    step_fns["Stationary pi"] = lambda prob, t: pi
    step_fns["W_K oracle"]    = lambda prob, t: (prob.unsqueeze(0) @ sub_integrate(
        K, v_mat_seq[t], beta_zero, rho_seq[t], rho_seq[t+1], dt,
        substeps=substeps)).squeeze(0)

    if checkpoint is not None:
        from models.network import DirectVtModel
        model = DirectVtModel(num_nodes=ds.n, num_times=ds.T, use_beta=False, dtype=DTYPE).to(device)
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=False))
        model.eval()

        def step_model(prob, t):
            gradV, beta = model.get_potential(t=t)
            P = sub_integrate(K, gradV, beta, rho_seq[t], rho_seq[t+1], dt, substeps=substeps)
            return (prob.unsqueeze(0) @ P).squeeze(0)

        step_fns["Model (ours)"] = step_model

    return step_fns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",       default="data/gastrulation/bio/val")
    parser.add_argument("--checkpoint", default=None,
                        help="Path to DirectVtModel .pt checkpoint (optional)")
    parser.add_argument("--substeps",   type=int, default=4)
    parser.add_argument("--device",     default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = args.device
    ds        = GraphFlowSamplesDataset.from_folder(args.data, dtype=DTYPE)
    K         = torch.tensor(ds.metadata["K"],  dtype=DTYPE, device=device)
    pi        = torch.tensor(ds.metadata["pi"], dtype=DTYPE, device=device)
    rho_seq   = ds.rho_gt_seq.to(device=device, dtype=DTYPE)
    v_mat_seq = ds.v_mat_seq.to(device=device, dtype=DTYPE)
    T  = ds.T
    dt = 1.0 / T

    print(f"\nDataset : {args.data}  (T={T}, n={ds.n})")
    print(f"Substeps: {args.substeps}")
    if args.checkpoint:
        print(f"Checkpoint: {args.checkpoint}")

    step_fns = build_step_fns(ds, rho_seq, v_mat_seq, K, pi, dt,
                               args.substeps, device, args.checkpoint)

    res_1 = run_onestep(step_fns, rho_seq, pi, T)
    res_m = run_multistep(step_fns, rho_seq, pi, T)

    print_table("ONE-STEP  (GT init → predict next timepoint)", res_1)
    print_perstep(res_1)

    print_table("MULTI-STEP  (propagate from t=0)", res_m)
    print_perstep(res_m)


if __name__ == "__main__":
    main()
