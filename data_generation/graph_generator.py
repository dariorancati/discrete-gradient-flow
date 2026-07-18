import numpy as np
from scipy.spatial import Delaunay


def make_planar_geometric_markov(n, grid_aspect=(1, 1), jitter=0.05, weight_sigma=0.25, seed=0):
    rng = np.random.default_rng(seed)
    ax, ay = grid_aspect
    m = int(np.round(np.sqrt(n * ax / ay)))
    k = int(np.ceil(n / m))
    xs = np.linspace(0, 1, m, endpoint=True)
    ys = np.linspace(0, 1, k, endpoint=True)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    P = np.stack([X.ravel(), Y.ravel()], axis=1)[:n]
    P += rng.normal(scale=jitter, size=P.shape)
    P = np.clip(P, 0.0, 1.0)

    tri = Delaunay(P)
    E = set()
    for simplex in tri.simplices:
        i, j, l = simplex
        E.update([tuple(sorted((i, j))), tuple(sorted((j, l))), tuple(sorted((l, i)))])
    E = sorted(E)

    W = np.zeros((n, n), dtype=np.float64)
    lengths = [np.linalg.norm(P[i] - P[j]) for i, j in E]
    mean_len = np.mean(lengths) if lengths else 1.0
    sigma = weight_sigma * mean_len

    for (i, j), d in zip(E, lengths):
        w = np.exp(-(d ** 2) / (2.0 * sigma ** 2))
        W[i, j] = W[j, i] = w
    np.fill_diagonal(W, 0.0)

    s = W.sum(axis=1)
    iso = np.where(s <= 0)[0]
    for i in iso:
        d = np.linalg.norm(P - P[i], axis=1)
        d[i] = np.inf
        j = int(np.argmin(d))
        w = np.exp(-(np.linalg.norm(P[i] - P[j]) ** 2) / (2.0 * sigma ** 2))
        W[i, j] = W[j, i] = max(w, 1e-6)
    s = W.sum(axis=1)

    K = W / s[:, None]
    pi = s / s.sum()
    return K, pi
