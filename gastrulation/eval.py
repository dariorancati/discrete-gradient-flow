import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import numpy as np
import torch

from models.network import EnergyNetwork, DirectVtModel
from models.dataset import GraphFlowSamplesDataset
from training.metrics import tv_distance, l2_distance, hellinger_distance
from training.dynamics import simulate_model_on_grid


def _dist(pred, obs):
    p = torch.tensor(pred, dtype=torch.float64)
    o = torch.tensor(obs, dtype=torch.float64)
    return {"TV": tv_distance(p, o), "L2": l2_distance(p, o), "Hellinger": hellinger_distance(p, o)}


@torch.no_grad()
def predict_with_model(model, K, init_prob, n_steps, n_particles=50_000,
                        device="cpu", dtype=torch.float64, seed=0):
    torch.manual_seed(seed)
    init_states = torch.multinomial(init_prob.to(dtype), n_particles, replacement=True)
    times = torch.linspace(0.0, 1.0, n_steps + 1, device=device, dtype=dtype)
    S = simulate_model_on_grid(model, K.to(device=device, dtype=dtype), None, None,
                                times, init_states.to(device), eval_point="left",
                                dtype=dtype, seed=seed)
    n_nodes = K.shape[0]
    return np.stack([
        (torch.bincount(S[t], minlength=n_nodes).to(dtype) / n_particles).cpu().numpy()
        for t in range(n_steps + 1)
    ])


def baseline_linear_interp(distributions, times, query_times):
    preds = []
    for qt in query_times:
        ir = np.searchsorted(times, qt)
        il = max(ir - 1, 0); ir = min(ir, len(times) - 1)
        if il == ir:
            preds.append(distributions[il].copy())
        else:
            alpha = float(np.clip((qt - times[il]) / (times[ir] - times[il] + 1e-16), 0, 1))
            p = (1 - alpha) * distributions[il] + alpha * distributions[ir]
            preds.append(p / p.sum())
    return np.stack(preds)


def baseline_independent_spline(distributions, times, query_times):
    from scipy.interpolate import CubicSpline
    n = distributions.shape[1]
    preds = np.zeros((len(query_times), n))
    for i in range(n):
        try:
            cs = CubicSpline(times, distributions[:, i], extrapolate=True)
            preds[:, i] = np.clip(cs(query_times), 0, None)
        except Exception:
            preds[:, i] = np.interp(query_times, times, distributions[:, i])
    row_sums = preds.sum(axis=1, keepdims=True)
    return preds / np.maximum(row_sums, 1e-16)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--data_dir", type=str, default="data/gastrulation/bio")
    p.add_argument("--preproc_dir", type=str, default="data/gastrulation/preprocessed")
    p.add_argument("--held_out", type=str, nargs="+", default=["E7.0", "E7.75"])
    p.add_argument("--n_particles", type=int, default=50_000)
    p.add_argument("--out_dir", type=str, default=None)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--embedding_dim", type=int, default=64)
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--model_type", type=str, default="energy", choices=["energy", "direct_vt"])
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if args.out_dir is None:
        args.out_dir = os.path.dirname(args.checkpoint)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)

    ds_train = GraphFlowSamplesDataset.from_folder(os.path.join(args.data_dir, "train"), dtype=torch.float64)
    meta = ds_train.metadata
    n = ds_train.n
    celltypes = meta.get("cell_types", [str(i) for i in range(n)])
    stages = meta.get("stages", [])
    times_all = np.array(meta.get("stage_times", []), dtype=np.float64)
    K_t = torch.tensor(np.array(meta["K"]), dtype=torch.float64, device=device)

    distributions = np.load(os.path.join(args.preproc_dir, "distributions.npy"))

    if args.model_type == "direct_vt":
        model = DirectVtModel(n, num_times=ds_train.T)
    else:
        model = EnergyNetwork(n, embedding_dim=args.embedding_dim, hidden_dim=args.hidden_dim)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt if isinstance(ckpt, dict) and "embedding.weight" in ckpt else ckpt)
    model.to(device).eval()

    stage_to_idx = {s: i for i, s in enumerate(stages)}
    results = {}

    for stage in args.held_out:
        if stage not in stage_to_idx:
            print(f"  [WARN] {stage} not found"); continue
        ho_idx = stage_to_idx[stage]
        qt = times_all[ho_idx]
        obs_dist = distributions[ho_idx]
        train_indices = [i for i in range(len(stages)) if i != ho_idx]
        before = [i for i in train_indices if times_all[i] < qt]
        if not before: continue
        start_idx = max(before, key=lambda i: times_all[i])
        init_prob = torch.tensor(distributions[start_idx], dtype=torch.float64, device=device)
        intervals = ho_idx - start_idx

        model_traj = predict_with_model(model, K_t, init_prob, intervals,
                                         args.n_particles, args.device, seed=args.seed)
        pred_model = model_traj[-1]

        tr_dists = distributions[train_indices]
        tr_times = times_all[train_indices]
        query_t = np.array([qt])
        pred_linear = baseline_linear_interp(tr_dists, tr_times, query_t)[0]
        pred_spline = baseline_independent_spline(tr_dists, tr_times, query_t)[0]

        metrics = {
            "model": _dist(pred_model, obs_dist),
            "linear_interp": _dist(pred_linear, obs_dist),
            "spline": _dist(pred_spline, obs_dist),
        }
        for name, m in metrics.items():
            print(f"  {stage} {name}: TV={m['TV']:.4f} L2={m['L2']:.4f} H={m['Hellinger']:.4f}")
        results[stage] = {"observed": obs_dist.tolist(), "model": pred_model.tolist(), "metrics": metrics}

    results["cell_types"] = celltypes
    out_json = os.path.join(args.out_dir, "eval_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[eval] Results saved: {out_json}")


if __name__ == "__main__":
    main()
