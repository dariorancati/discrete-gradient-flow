import torch
from .dynamics import simulate_model_on_grid, sub_integrate


@torch.no_grad()
def tv_distance(P, Q, eps=1e-12):
    P = torch.as_tensor(P, dtype=torch.float64).clamp_min(0)
    Q = torch.as_tensor(Q, dtype=torch.float64).clamp_min(0)
    P = P / (P.sum() + eps)
    Q = Q / (Q.sum() + eps)
    return float(0.5 * (P - Q).abs().sum())


@torch.no_grad()
def l2_distance(P, Q, eps=1e-12):
    P = torch.as_tensor(P, dtype=torch.float64).clamp_min(0)
    Q = torch.as_tensor(Q, dtype=torch.float64).clamp_min(0)
    P = P / (P.sum() + eps)
    Q = Q / (Q.sum() + eps)
    return float(torch.linalg.vector_norm(P - Q, ord=2))


@torch.no_grad()
def hellinger_distance(P, Q, eps=1e-12):
    P = torch.as_tensor(P, dtype=torch.float64).clamp_min(0)
    Q = torch.as_tensor(Q, dtype=torch.float64).clamp_min(0)
    P = P / (P.sum() + eps)
    Q = Q / (Q.sum() + eps)
    diff = torch.sqrt(P + eps) - torch.sqrt(Q + eps)
    return float(torch.sqrt(0.5 * (diff * diff).sum()))


@torch.no_grad()
def get_forecast_metrics(model, ds_val, metrics=None, device="cpu", dtype=torch.float64):
    if metrics is None:
        metrics = ["tv", "l2", "hellinger", "v_beta_l2"]

    metric_dict = {}
    T = ds_val.T
    K = torch.tensor(ds_val.metadata["K"], dtype=dtype, device=device)
    pi = torch.tensor(ds_val.metadata["pi"], dtype=dtype, device=device)
    times = torch.linspace(0.0, 1.0, T + 1, device=device)
    states = ds_val.samples_tm.to(device)
    initial_states = states[0]

    rho_seq_sim = ds_val.rho_gt_seq.to(device=device, dtype=dtype) if ds_val.rho_gt_seq is not None else None
    S = simulate_model_on_grid(model, K, pi, rho_seq_sim, times, initial_states,
                                eval_point="left", dtype=dtype, seed=None, gt_prob=False)

    for metric in metrics:
        if metric == "tv":
            vals = []
            for t in range(1, T):
                B_gt = states[t].shape[0]
                p_gt = torch.bincount(states[t], minlength=K.size(0)).to(dtype) / B_gt
                B_fc = S[t].shape[0]
                p_fc = torch.bincount(S[t], minlength=K.size(0)).to(dtype) / B_fc
                vals.append(tv_distance(p_gt, p_fc))
            metric_dict["TV"] = {"mean": sum(vals) / len(vals), "max": max(vals), "min": min(vals)}

        elif metric == "l2":
            vals = []
            for t in range(1, T):
                B_gt = states[t].shape[0]
                p_gt = torch.bincount(states[t], minlength=K.size(0)).to(dtype) / B_gt
                B_fc = S[t].shape[0]
                p_fc = torch.bincount(S[t], minlength=K.size(0)).to(dtype) / B_fc
                vals.append(l2_distance(p_gt, p_fc))
            metric_dict["L2"] = {"mean": sum(vals) / len(vals), "max": max(vals), "min": min(vals)}

        elif metric == "hellinger":
            vals = []
            for t in range(1, T):
                B_gt = states[t].shape[0]
                p_gt = torch.bincount(states[t], minlength=K.size(0)).to(dtype) / B_gt
                B_fc = S[t].shape[0]
                p_fc = torch.bincount(S[t], minlength=K.size(0)).to(dtype) / B_fc
                vals.append(hellinger_distance(p_gt, p_fc))
            metric_dict["Hellinger"] = {"mean": sum(vals) / len(vals), "max": max(vals), "min": min(vals)}

        elif metric == "v_beta_l2":
            V_gt = ds_val.metadata.get("V")
            beta_gt = ds_val.metadata.get("beta")
            if V_gt is None or beta_gt is None:
                metric_dict["VBeta"] = {"available": False}
                continue
            V_gt_t = torch.as_tensor(V_gt, dtype=torch.float64).cpu()
            gradV_pred, beta_pred = model.get_potential()
            gradV_pred = gradV_pred.to("cpu", dtype=torch.float64)
            beta_pred_val = float(beta_pred.item())
            gradV_gt = V_gt_t.unsqueeze(1) - V_gt_t.unsqueeze(0)
            abs_l2 = torch.linalg.vector_norm((gradV_pred - gradV_gt).flatten(), ord=2).item()
            gt_norm = torch.linalg.vector_norm(gradV_gt.flatten(), ord=2).item()
            rel_l2 = abs_l2 / (gt_norm + 1e-12)
            beta_gt_val = float(beta_gt)
            beta_abs_err = abs(beta_pred_val - beta_gt_val)
            beta_rel_err = beta_abs_err / (abs(beta_gt_val) + 1e-12)
            metric_dict["VBeta"] = {
                "available": True,
                "gradV_abs_l2": abs_l2,
                "gradV_rel_l2": rel_l2,
                "beta_abs_err": beta_abs_err,
                "beta_rel_err": beta_rel_err,
                "beta_pred": beta_pred_val,
                "beta_gt": beta_gt_val,
            }

    return metric_dict


@torch.no_grad()
def get_onestep_metrics(model, ds_val, device="cpu", dtype=torch.float64):
    T = ds_val.T
    n = ds_val.n
    K = torch.tensor(ds_val.metadata["K"], dtype=dtype, device=device)
    pi = torch.tensor(ds_val.metadata["pi"], dtype=dtype, device=device)
    rho_seq = ds_val.rho_gt_seq.to(device=device, dtype=dtype)
    dt = 1.0 / T

    tvs, l2s, hs = [], [], []
    for t in range(T - 1):
        prob_t = (rho_seq[t] * pi).clamp_min(0)
        prob_t = prob_t / prob_t.sum()
        prob_tp1 = (rho_seq[t + 1] * pi).clamp_min(0)
        prob_tp1 = prob_tp1 / prob_tp1.sum()

        gradV, beta = model.get_potential(t=t)
        P = sub_integrate(K, gradV, beta, rho_seq[t], rho_seq[t + 1], dt, substeps=4)
        prob_pred = (prob_t.unsqueeze(0) @ P).squeeze(0).clamp_min(0)
        prob_pred = prob_pred / prob_pred.sum()

        tvs.append(tv_distance(prob_pred, prob_tp1))
        l2s.append(l2_distance(prob_pred, prob_tp1))
        hs.append(hellinger_distance(prob_pred, prob_tp1))

    def _stats(vals):
        return {"mean": sum(vals) / len(vals), "max": max(vals), "min": min(vals), "per_step": vals}

    return {"TV": _stats(tvs), "L2": _stats(l2s), "Hellinger": _stats(hs)}
