import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import csv
import glob
import json
from pathlib import Path

import torch

from models.network import EnergyNetwork


def _infer_dims(state_dict):
    emb_w = state_dict["embedding.weight"]
    v_w = state_dict["v_head.weight"]
    return int(emb_w.shape[0]), int(emb_w.shape[1]), int(v_w.shape[1])


def _load_meta(data_folder):
    for sub in ("val", ""):
        p = Path(data_folder) / sub / "metadata.json"
        if p.exists():
            with open(p) as f:
                return json.load(f)
    return {}


def evaluate_checkpoint(model_pt, data_folder=None, flip_beta=False):
    ckpt = torch.load(model_pt, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
        V_gt = ckpt.get("V_gt")
        beta_gt = ckpt.get("beta_gt")
    else:
        state = ckpt
        V_gt, beta_gt = None, None

    n_nodes, emb_dim, hid_dim = _infer_dims(state)
    model = EnergyNetwork(n_nodes, emb_dim, hid_dim)
    model.load_state_dict(state)
    model.eval()

    if V_gt is None and data_folder:
        meta = _load_meta(data_folder)
        V_gt = meta.get("V")
        beta_gt = meta.get("beta")

    if V_gt is None or beta_gt is None:
        return None

    with torch.no_grad():
        gradV_pred, beta_pred = model.get_potential()
        gradV_pred = gradV_pred.double()
        beta_pred_val = float(beta_pred.item())

    V_gt_t = torch.as_tensor(V_gt, dtype=torch.float64)
    gradV_gt = V_gt_t.unsqueeze(1) - V_gt_t.unsqueeze(0)
    abs_l2 = torch.linalg.vector_norm((gradV_pred - gradV_gt).flatten(), ord=2).item()
    gt_norm = torch.linalg.vector_norm(gradV_gt.flatten(), ord=2).item()

    if flip_beta:
        beta_pred_val = -beta_pred_val

    return {
        "gradV_rel_l2": abs_l2 / (gt_norm + 1e-12),
        "beta_rel_err": abs(beta_pred_val - float(beta_gt)) / (abs(float(beta_gt)) + 1e-12),
        "beta_pred": beta_pred_val,
        "beta_gt": float(beta_gt),
        "n_nodes": n_nodes,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp_dir", type=str, required=True)
    p.add_argument("--flip_beta", action="store_true")
    p.add_argument("--min_beta", type=float, default=0.0)
    p.add_argument("--out_csv", type=str, default=None)
    p.add_argument("--out_json", type=str, default=None)
    args = p.parse_args()

    model_pts = glob.glob(os.path.join(args.exp_dir, "**", "model.pt"), recursive=True)
    model_pts += glob.glob(os.path.join(args.exp_dir, "**", "vbeta_best.pt"), recursive=True)

    results = []
    for mpt in sorted(model_pts):
        run_dir = os.path.dirname(mpt)
        res = evaluate_checkpoint(mpt, data_folder=run_dir, flip_beta=args.flip_beta)
        if res is None:
            continue
        if res["beta_gt"] < args.min_beta:
            continue
        res["checkpoint"] = mpt
        results.append(res)
        print(f"{mpt}: gradV_rel={res['gradV_rel_l2']:.4e}  beta_rel={res['beta_rel_err']:.4e}")

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)

    if args.out_csv and results:
        with open(args.out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)

    print(f"\nTotal: {len(results)} runs evaluated.")


if __name__ == "__main__":
    main()
