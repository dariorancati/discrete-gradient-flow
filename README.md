# Learning Discrete Diffusion of Graphs via Free-Energy Gradient Flows

Official code for the paper:

> **Learning Discrete Diffusion of Graphs via Free-Energy Gradient Flows**  
> Dario Rancati, Jan Maas, Francesco Locatello  
> [https://arxiv.org/abs/2604.11311](https://arxiv.org/abs/2604.11311)  
> *Main conference paper at ICML 2026*

---

## Installation

We recommend Python 3.11 with PyTorch ≥ 2.1.

**Option A — conda (standard)**

```bash
conda env create -f environment.yml
conda activate discgf
```

**Option B — pip only** (use this on HPC clusters or anywhere conda cannot reach the internet)

```bash
# Into any existing Python ≥ 3.11 environment:
pip install -r requirements.txt
```

**Option C — clone an existing local environment** (fastest on air-gapped clusters)

```bash
conda create -n discgf --clone <your-existing-env>
conda activate discgf
```

> **Note on OpenFIM**: OpenFIM is the main baseline our synthetic experiments are benchmarked against (see the paper and `notebooks/openfim-baseline-comparison.ipynb`). If it reports version conflicts during installation, install it separately following the native instructions at the [OpenFIM repository](https://github.com/FIM4Science/OpenFIM) before installing the remaining dependencies. It may require a manual CUDA-wheel selection matching your driver. It is only needed to reproduce the results against it on synthetic data.

---

## Geodesic computation

The W_K geodesic computation solves, for each consecutive time interval, the quadratic programme

```
min  ψᵀ M ψ   s.t.   div_K(ψ) = δρ
```

via a Schur-complement Cholesky factorisation.  Given a folder of pre-built graph files (each `.pt` file containing a row-stochastic kernel `K` and stationary measure `π`), run:

```bash
python scripts/compute_geodesics.py \
    --graph_base   data/graphs \
    --out_root     data/geodesics \
    --kinds        planar \
    --sizes        20 50 100 \
    --betas        0.1 0.5 1.0 \
    --sample_sizes 2000 5000 \
    --T            101 \
    --epochs       3
```

The script:
1. Draws random energy potentials V and initial conditions ρ₀.
2. Integrates the Fokker–Planck ODE (Euler, `torchdiffeq`) to obtain a trajectory ρ(t).
3. Solves the local geodesic QP at each step to obtain the flux matrix ψ.
4. Trains a small `EnergyNetwork` on the resulting dataset.
5. Runs a peakedness check and saves the model only if the forecast is non-degenerate.

Outputs per run are written to `<out_root>/<kind>/graphsize_<n>/<graph_stem>/beta<b>_samples<N>/`.

Alternatively, generate a standalone synthetic dataset (then train separately):

```bash
python data_generation/generate_dataset.py \
    --n 20 --beta 0.5 --T 101 --N_samples 5000 \
    --output_dir data/synthetic_example --seed 42
```

---

## Training

Once a geodesic dataset exists (either from `generate_dataset.py` or `compute_geodesics.py`), train a network with:

```bash
python training/train.py -f configs/synthetic_example.yaml
```

or equivalently with CLI overrides:

```bash
python training/train.py \
    --data_folder  data/synthetic_example \
    --output_folder experiments/synthetic_example \
    --model_type   energy \
    --epochs       100 \
    --lr           5e-4
```

Training automatically logs the following metrics to `experiments/<name>/metrics.jsonl` at every epoch:

- **Hellinger distance** (mean and max over time steps) between the simulated and ground-truth distributions, computed via full forward simulation using `torchdiffeq`.
- **Relative ∇V error** (`gradV_rel_l2`): relative L₂ distance between the predicted gradient-of-potential matrix and the ground-truth one stored in `metadata.json`.
- **Relative β error** (`beta_rel_err`): relative error on the scalar diffusion coefficient β.

The best checkpoint (by validation loss) is saved as `vbeta_best.pt`.

To post-hoc evaluate V/β metrics across a batch of saved checkpoints:

```bash
python scripts/eval_vbeta.py \
    --exp_dir experiments/ \
    --out_csv results/vbeta.csv \
    --out_json results/vbeta.json
```

To reproduce the main results figure (Ours vs OpenFIM, aggregated by graph class and β), open `notebooks/openfim-baseline-comparison.ipynb` and set `OPENFIM_ROOT` and `TRAINVAL_ROOT` to your experiment directories.

---

## Gastrulation (real data)

The gastrulation pipeline fits a **time-dependent** model (`DirectVtModel`) to single-cell RNA-seq snapshots from the mouse gastrulation atlas (Pijuan-Sala et al. 2019).

The pipeline has two improvements over the synthetic baseline:

1. **Robust geodesic computation**: The `wk_solver_gastrulation` solver applies five robustness fixes — density clipping, midpoint-θ interpolation, a soft penalised formulation, a log-ratio fallback, and automatic pinning to the highest-π node — to handle the near-singular densities that arise in real data.

2. **Time-dependent V and β**: The `DirectVtModel` maintains a separate potential table `V[T, n]` and diffusion coefficient `log_β[T]` for each time step, allowing the model to capture the non-stationary dynamics of developmental trajectories.

### Step 1 — Download the dataset

The gastrulation atlas (Pijuan-Sala et al. 2019) can be downloaded via `scvelo`:

```python
import scvelo as scv
adata = scv.datasets.gastrulation()   # downloads ~4 GB, returns AnnData
adata.write("data/gastrulation/raw/atlas.h5ad")
```

Alternatively, download it directly from the [Marioni lab page](https://marionilab.cruk.cam.ac.uk/MouseGastrulation2018/) or from [cellxgene](https://cellxgene.cziscience.com/collections/c9706a92-0e5f-46c1-96d8-20e42467f287). Place the resulting `.h5ad` file at `data/gastrulation/raw/atlas.h5ad`.

### Step 2 — Preprocess

```bash
python gastrulation/preprocess.py \
    --h5ad_path  data/gastrulation/raw/atlas.h5ad \
    --out_dir    data/gastrulation/preprocessed \
    --min_cells  50
```

### Step 3 — Build geodesic dataset

```bash
python gastrulation/build_dataset.py \
    --preproc_dir data/gastrulation/preprocessed \
    --out_base    data/gastrulation \
    --kernel      bio \
    --robust_solver \
    --rho_clip    1e-4
```

The `--kernel bio` flag uses the biological lineage graph derived from Pijuan-Sala 2019 Fig. 5.  Pass `--kernel data` to use a kNN graph built from PCA embeddings instead (requires `--skip_knn` to be absent in the preprocess step).

### Step 4 — Train

```bash
python training/train.py -f configs/gastrulation_bio.yaml
```

### Step 5 — Evaluate

```bash
python gastrulation/eval.py \
    --checkpoint  experiments/gastrulation_bio/vbeta_best.pt \
    --data_dir    data/gastrulation/bio \
    --preproc_dir data/gastrulation/preprocessed \
    --held_out    E7.0 E7.75 \
    --n_particles 50000
```

Results (TV, L₂, Hellinger vs. linear interpolation and cubic spline baselines) are written to `eval_results.json` in the checkpoint directory.

### Gastrulation baselines and matexp direct baseline

To reproduce the full comparison table (Persistence, K random-walk, Stationary π, W_K oracle, Model) reported in the paper:

```bash
python gastrulation/baselines.py \
    --checkpoint experiments/gastrulation_bio/vbeta_best.pt \
    --data        data/gastrulation/bio/val \
    --substeps    4
```

The matrix-exponential direct baseline (fits V and β via `exp(Qᵀ t) @ ρ(0)`, no geodesic solver needed) can be run independently:

```bash
python training/matexp_baseline.py \
    --data-folder data/gastrulation/bio/val \
    --epochs 500 --lr 0.02
```

To reproduce all gastrulation numbers in one place, open `notebooks/gastrulation-results.ipynb`.

---

## Repository structure

```
├── notebooks/
│   ├── openfim-baseline-comparison.ipynb  Main results figure (Ours vs OpenFIM)
│   └── gastrulation-results.ipynb         Gastrulation comparison table + matexp baseline
├── data_generation/
│   ├── graph_generator.py      Planar geometric Markov chain construction
│   └── generate_dataset.py     Synthetic dataset generator (FP ODE + geodesic QP)
├── models/
│   ├── network.py              EnergyNetwork (time-invariant) + DirectVtModel (time-dependent)
│   └── dataset.py              GraphFlowSamplesDataset
├── training/
│   ├── dynamics.py             Rate matrix, sub-integration, forward simulation
│   ├── loops.py                Training and evaluation loops
│   ├── metrics.py              TV / L2 / Hellinger / VBeta metric computation
│   ├── train.py                Main training entry point
│   └── matexp_baseline.py      Direct V+β baseline via matrix exponential (no geodesics)
├── scripts/
│   ├── compute_geodesics.py    Combined geodesic + train + peakedness pipeline
│   └── eval_vbeta.py           Post-hoc V/β evaluation across checkpoints
├── gastrulation/
│   ├── preprocess.py           h5ad loading, stage/celltype filtering, distributions
│   ├── build_dataset.py        Biological kernel + robust W_K solver + dataset saving
│   ├── eval.py                 Held-out evaluation vs. baselines
│   └── baselines.py            Trajectory baselines (Persistence, K RW, π, W_K oracle, Model)
└── configs/
    ├── synthetic_example.yaml
    └── gastrulation_bio.yaml
```

---

## Citation

```bibtex
@inproceedings{rancati2026discrete,
  title     = {Learning Discrete Diffusion of Graphs via Free-Energy Gradient Flows},
  author    = {Rancati, Dario and Maas, Jan and Locatello, Francesco},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2604.11311}
}
```
