import torch


def logmean(a, b, eps=1e-16):
    a = a.clamp_min(eps)
    b = b.clamp_min(eps)
    num = a - b
    den = a.log() - b.log()
    return torch.where(den.abs() > 1e-16, num / den, a)


def build_rates_from_network(K, gradV, beta, rho, eps=1e-16, rho_tp1=None):
    rho_rate = 0.5 * (rho + rho_tp1) if rho_tp1 is not None else rho
    rho_i = rho_rate.unsqueeze(1)
    rho_j = rho_rate.unsqueeze(0)
    theta = logmean(rho_i, rho_j, eps)

    rho_i_log = rho.unsqueeze(1)
    rho_j_log = rho.unsqueeze(0)
    drive = gradV + beta * (rho_j_log.clamp_min(eps).log() - rho_i_log.clamp_min(eps).log())
    pos = torch.relu(drive)

    w = K * theta / rho_i
    Q = w * pos
    Q = Q - torch.diag(Q.sum(dim=1))
    return Q


@torch.no_grad()
def transition_matrix_from_Q(Q, dt):
    P = torch.linalg.matrix_exp(dt * Q)
    P = P.clamp_min(0)
    P = P / P.sum(dim=1, keepdim=True).clamp_min(1e-16)
    return P


@torch.no_grad()
def sub_integrate(K, gradV, beta, rho_t, rho_tp1, dt, substeps=1, eps=1e-16):
    n = K.size(0)
    device, dtype = rho_t.device, rho_t.dtype
    P_eff = torch.eye(n, dtype=dtype, device=device)
    dt_sub = dt / substeps
    S = substeps
    for k in range(S):
        rho_start = ((S - k) * rho_t + k * rho_tp1) / S
        rho_end = ((S - k - 1) * rho_t + (k + 1) * rho_tp1) / S
        Q = build_rates_from_network(K, gradV, beta, rho_start, eps=eps, rho_tp1=rho_end)
        P = transition_matrix_from_Q(Q, dt_sub)
        P_eff = P_eff @ P
    P_eff = P_eff.clamp_min(0)
    P_eff = P_eff / P_eff.sum(dim=1, keepdim=True).clamp_min(1e-16)
    return P_eff


@torch.no_grad()
def sample_categorical_rows(probs, generator=None):
    u = torch.rand(probs.size(0), generator=generator, device=probs.device).unsqueeze(1)
    cdf = probs.cumsum(dim=1)
    idx = (u > cdf).sum(dim=1)
    return idx.clamp(max=probs.size(1) - 1).to(torch.int64)


@torch.no_grad()
def forecast_step(Q, t0, t1, states, eval_point="left", dtype=torch.float64):
    dt = float(t1 - t0)
    if dt <= 0:
        return states
    P = transition_matrix_from_Q(Q, dt)
    row_probs = P.index_select(0, states)
    return sample_categorical_rows(row_probs)


@torch.no_grad()
def simulate_model_on_grid(model, K, pi, rho_seq, times, init_states,
                            eval_point="left", dtype=torch.float64,
                            seed=None, gt_prob=False, substeps=4):
    device = init_states.device
    times = torch.as_tensor(times, dtype=dtype, device=device)
    if seed is not None:
        torch.manual_seed(int(seed))

    states = init_states.to(device=device, dtype=torch.int64).clone()
    T, B = times.numel(), states.numel()
    S = torch.empty((T, B), dtype=torch.int64, device=device)
    S[0] = states

    for k in range(T - 1):
        if gt_prob and rho_seq is not None:
            states = torch.multinomial(rho_seq[k] * pi, B, replacement=True)

        if rho_seq is not None:
            rho_k = rho_seq[k].to(device=device, dtype=dtype)
            rho_kp1 = rho_seq[k + 1].to(device=device, dtype=dtype) if (k + 1) < rho_seq.shape[0] else None
        else:
            emp_prob = torch.bincount(states, minlength=K.size(0)).to(device=device, dtype=dtype) / B
            rho_k = emp_prob.clamp_min(1e-6)
            rho_k = rho_k / rho_k.sum()
            rho_kp1 = None

        gradV, beta = model.get_potential(t=k)
        dt = float(times[k + 1].item()) - float(times[k].item())

        if substeps > 1 and rho_kp1 is not None:
            P = sub_integrate(K, gradV, beta, rho_k, rho_kp1, dt, substeps=substeps)
            row_probs = P.index_select(0, states)
            states = sample_categorical_rows(row_probs)
        else:
            Q = build_rates_from_network(K, gradV, beta, rho_k, eps=1e-16, rho_tp1=rho_kp1)
            states = forecast_step(Q, float(times[k].item()), float(times[k + 1].item()),
                                   states, eval_point=eval_point, dtype=dtype)
        S[k + 1] = states
    return S


@torch.no_grad()
def empirical_distributions(S, n, dtype=torch.float64):
    T, B = S.shape
    out = torch.zeros((T, n), device=S.device, dtype=dtype)
    ones = torch.ones(B, device=S.device, dtype=dtype)
    for t in range(T):
        out[t].scatter_add_(0, S[t], ones)
    return out / B
