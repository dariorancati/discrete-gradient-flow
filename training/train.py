import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import time
import yaml
import torch
import torch.nn.functional as F
from datetime import datetime

from models.network import EnergyNetwork, DirectVtModel
from models.dataset import GraphFlowSamplesDataset
from training.loops import train_one_epoch_v2, evaluate_v2
from training.metrics import get_forecast_metrics, get_onestep_metrics

BANNER = "=" * 60


def parse_args():
    mini = argparse.ArgumentParser(add_help=False)
    mini.add_argument("-f", "--config", type=str, default=None)
    known, _ = mini.parse_known_args()

    p = argparse.ArgumentParser(parents=[mini])
    p.add_argument("--data_folder", type=str)
    p.add_argument("--output_folder", type=str, default=None)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-6)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--steps_per_epoch", type=int, default=1000)
    p.add_argument("--val_steps", type=int, default=200)
    p.add_argument("--use_rho_gt", action="store_true")
    p.add_argument("--embedding_dim", type=int, default=32)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--no_progress", action="store_true")
    p.add_argument("--model_type", type=str, default="energy", choices=["energy", "direct_vt"])
    p.add_argument("--use_beta", type=lambda x: str(x).lower() != "false", default=True)

    if known.config:
        with open(known.config) as fh:
            cfg = yaml.safe_load(fh) or {}
        p.set_defaults(**cfg)

    args = p.parse_args()
    if args.data_folder is None:
        raise ValueError("data_folder is required.")
    return args


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(args.seed)

    folder = os.path.expanduser(args.data_folder)
    ds_train = GraphFlowSamplesDataset.from_folder(os.path.join(folder, "train"), dtype=torch.float64)
    ds_val = GraphFlowSamplesDataset.from_folder(os.path.join(folder, "val"), dtype=torch.float64)

    if args.model_type == "direct_vt":
        model = DirectVtModel(
            num_nodes=ds_train.n,
            num_times=ds_train.T,
            use_beta=args.use_beta,
        ).to(device)
    else:
        model = EnergyNetwork(
            num_nodes=ds_train.n,
            embedding_dim=args.embedding_dim,
            hidden_dim=args.hidden_dim,
        ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    dataset_name = os.path.basename(os.path.normpath(folder))
    base_output = os.path.expanduser(args.output_folder) if args.output_folder else f"./experiments/{dataset_name}"
    save_dir = ensure_dir(base_output)

    facts = {
        "n_nodes": ds_train.n,
        "T_snapshots": ds_train.T,
        "M_samples": ds_train.M,
        "n_params": sum(p.numel() for p in model.parameters()),
        "model_type": args.model_type,
        "start_time": datetime.utcnow().isoformat() + "Z",
    }
    with open(os.path.join(save_dir, "run_facts.json"), "w") as f:
        json.dump(facts, f, indent=2)

    print(f"{BANNER}\n[TRAIN] {dataset_name}  n={ds_train.n}  T={ds_train.T}  device={device}\n{BANNER}")

    best_val = float("inf")
    metrics_path = os.path.join(save_dir, "metrics.jsonl")
    run_t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        tr = train_one_epoch_v2(
            model, ds_train, optimizer,
            device=device, batch_size=args.batch_size,
            steps_per_epoch=args.steps_per_epoch,
            use_rho_gt=args.use_rho_gt, grad_clip=args.grad_clip,
            seed=args.seed + epoch, show_progress=not args.no_progress,
        )
        va = evaluate_v2(
            model, ds_val,
            device=device, batch_size=args.batch_size,
            steps=args.val_steps, use_rho_gt=args.use_rho_gt,
            seed=args.seed + epoch, show_progress=not args.no_progress,
        )
        forecast = get_forecast_metrics(model, ds_val,
                                        metrics=["tv", "l2", "hellinger", "v_beta_l2"],
                                        device=device)
        onestep = get_onestep_metrics(model, ds_val, device=device)

        H = forecast.get("Hellinger", {})
        OS_H = onestep.get("Hellinger", {})
        VBeta = forecast.get("VBeta", {"available": False})

        betas = F.softplus(model.log_beta)
        if betas.numel() == 1:
            beta_str = f"{float(betas.item()):.4f}"
        else:
            beta_str = f"[{float(betas.min()):.3f}..{float(betas.max()):.3f}]"

        vbeta_str = (
            f"gradV_rel={VBeta['gradV_rel_l2']:.4e} beta_rel={VBeta['beta_rel_err']:.4e}"
            if VBeta.get("available") else "VBeta=N/A"
        )

        print(
            f"[{epoch:03d}] train={tr:.6f} val={va:.6f} beta={beta_str} "
            f"H={H.get('mean', float('nan')):.4e}/{H.get('max', float('nan')):.4e} "
            f"H_1step={OS_H.get('mean', float('nan')):.4e} {vbeta_str}"
        )

        record = {
            "epoch": epoch, "train_loss": tr, "val_loss": va,
            "H_mean": H.get("mean"), "H_max": H.get("max"),
            "OS_H_mean": OS_H.get("mean"),
            "VBeta_gradV_rel_l2": VBeta.get("gradV_rel_l2"),
            "VBeta_beta_rel_err": VBeta.get("beta_rel_err"),
        }
        with open(metrics_path, "a") as f:
            f.write(json.dumps(record) + "\n")

        with open(os.path.join(save_dir, f"epoch_{epoch:03d}_forecast.json"), "w") as f:
            json.dump(forecast, f, indent=2)

        if va + 1e-6 < best_val:
            best_val = va
            ckpt_path = os.path.join(save_dir, "vbeta_best.pt")
            torch.save(model.state_dict(), ckpt_path)
            print(f"  [*] Checkpoint saved: {ckpt_path}")

    dur = time.perf_counter() - run_t0
    summary = {"best_val": best_val, "total_time_min": dur / 60.0, "epochs": args.epochs}
    with open(os.path.join(save_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"{BANNER}\n[DONE] {dataset_name}  best_val={best_val:.6f}  {dur/60:.2f} min\n{BANNER}")


if __name__ == "__main__":
    main()
