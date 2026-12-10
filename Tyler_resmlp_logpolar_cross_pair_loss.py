# -*- coding: utf-8 -*-
"""resmlp_logpolar_cross_pair_loss.py"""

import argparse
import copy
import json
import time
from datetime import datetime
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for headless HPC nodes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

# ---------------------------------------------------------------------------
# 0. CLI Arguments, Paths & Reproducibility
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description='Antenna calibration with Log-Polar Pre-Norm ResMLP')
parser.add_argument('--exp-name', type=str, default='resmlp_logpolar_gain_plus_pair')
parser.add_argument('--n-ant', type=int, default=25)
parser.add_argument('--n-samples', type=int, default=20000)
parser.add_argument('--hidden', type=int, default=512)
parser.add_argument('--num-blocks', type=int, default=4)
parser.add_argument('--dropout', type=float, default=0.1)
parser.add_argument('--epochs', type=int, default=100)
parser.add_argument('--batch-size', type=int, default=256)
parser.add_argument('--lr', type=float, default=3e-4)
parser.add_argument('--weight-decay', type=float, default=1e-3)
parser.add_argument('--seed', type=int, default=17)
args = parser.parse_args()

SEED = args.seed
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Paths configured for Caltech HPC
HPC_PROJECT_ROOT = Path('/groups/mlprojects/radio-interferometry')
SRC = HPC_PROJECT_ROOT / 'data' / 'cs163_random_data_cross_200k'

# Shared cache directory (keyed by N_ANT to avoid shape mismatches)
CACHE_DIR = Path.home() / 'cs_163' / 'cache'
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CACHE = CACHE_DIR / f'cross_first{args.n_ant}.npz'

# Organized per-run output directory in ~/cs_163/results/
RUN_ID = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{args.exp_name}_n{args.n_ant}_{args.n_samples // 1000}k"
RESULTS_DIR = Path.home() / 'cs_163' / 'results' / RUN_ID
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

with open(RESULTS_DIR / 'config.json', 'w') as f:
    json.dump({**vars(args), 'run_id': RUN_ID, 'device': str(DEVICE)}, f, indent=2)

# Check HPC project folder first, fall back to local Downloads path
HPC_POS = Path.home() / 'cs_163' / 'cs163_tensors_sim' / 'antpos_wavelengths.npy'
LOCAL_POS = Path('/Users/tylergatewood/Downloads/cs163_tensors_sim/antpos_wavelengths.npy')
POS = HPC_POS if HPC_POS.exists() else LOCAL_POS

N_ANT = args.n_ant
HIDDEN = args.hidden
LR = args.lr
BATCH_SIZE = args.batch_size
EPOCHS = args.epochs

print('device:', DEVICE)
print('results dir:', RESULTS_DIR)
print('config:', vars(args))

# ---------------------------------------------------------------------------
# 1. Load the first N_ANT antennas
# ---------------------------------------------------------------------------
for name in ('cs163_vis.h5', 'cs163_gains.h5'):
    with h5py.File(SRC / name, 'r') as f:
        print(name)
        f.visititems(lambda k, d: print('   ', k, d.shape, d.dtype) if isinstance(d, h5py.Dataset) else None)
        for k, v in f.attrs.items():
            print('    attr', k, v)


def largest_dataset(f):
    found = []
    f.visititems(lambda k, d: found.append(d) if isinstance(d, h5py.Dataset) else None)
    return max(found, key=lambda d: d.size)


def squeeze(a):
    """Drop size-1 axes, but keep the sample axis."""
    return a.reshape(a.shape[0], *[s for s in a.shape[1:] if s != 1])


def to_complex(a):
    """(n, ...) complex, or float with one size-2 (real, imag) axis -> complex64 (n, ...)."""
    if np.iscomplexobj(a):
        return a.astype(np.complex64)
    ax = [i for i in range(1, a.ndim) if a.shape[i] == 2]
    assert len(ax) == 1, f'cannot find the real/imag axis in shape {a.shape}'
    a = np.moveaxis(a.astype(np.float32), ax[0], -1)
    return a[..., 0] + 1j * a[..., 1]


if CACHE.exists():
    d = np.load(CACHE)
    X, Y, M = d['X'], d['Y'], d['M']
    print('Loaded cached subset from', CACHE)
else:
    assert SRC.exists(), f'{SRC} not found; verify the HPC data path'
    fv, fg = h5py.File(SRC / 'cs163_vis.h5', 'r'), h5py.File(SRC / 'cs163_gains.h5', 'r')
    vis, gains = largest_dataset(fv), largest_dataset(fg)
    print('vis:', vis.name, vis.shape, vis.dtype, '| gains:', gains.name, gains.shape, gains.dtype)

    g_all = to_complex(squeeze(gains[()]))                  # (n, K)
    n, K = g_all.shape
    assert vis.shape[0] == n, 'vis and gains disagree on the number of samples'

    probe = to_complex(squeeze(vis[:1]))
    if probe.shape[1:] == (K, K):                           # one K x K matrix per sample
        layout = 'matrix'
    elif probe.ndim == 2:                                   # one value per baseline
        layout, B = 'baseline', probe.shape[1]
        ants = {}
        for f in (fv, fg):
            f.visititems(lambda k, d: ants.update({k: d[()]}) if isinstance(d, h5py.Dataset)
                         and d.shape == (B,) and np.issubdtype(d.dtype, np.integer) else None)
        if len(ants) == 2:                                  # e.g. ant_1_array / ant_2_array
            a1, a2 = (ants[k] for k in sorted(ants))
            _, idx = np.unique(np.concatenate([a1, a2]), return_inverse=True)   # antenna number -> 0..K-1
            a1, a2 = idx[:B], idx[B:]
        else:
            assert B == K * (K + 1) // 2, f'{B} baselines and no antenna index arrays; check the inspection output'
            a1, a2 = np.triu_indices(K)
            print('WARNING: no antenna index arrays found; assuming row-major upper triangle')
        keep = np.where((a1 < N_ANT) & (a2 < N_ANT))[0]
        assert len(keep) == N_ANT * (N_ANT + 1) // 2, f'found {len(keep)} baselines among the first {N_ANT} antennas'
    else:
        raise ValueError(f'unexpected vis layout {vis.shape} {vis.dtype}; check the inspection output')
    print('layout:', layout)

    X = np.zeros((n, 2, N_ANT, N_ANT), np.float32)
    t0 = time.time()
    for s in range(0, n, 500):
        blk = to_complex(squeeze(vis[s:s + 500]))
        if layout == 'matrix':
            V = blk[:, :N_ANT, :N_ANT]
        else:
            V = np.zeros((len(blk), N_ANT, N_ANT), np.complex64)
            V[:, a2[keep], a1[keep]] = blk[:, keep].conj()   # lower triangle first...
            V[:, a1[keep], a2[keep]] = blk[:, keep]          # ...so the stored value wins on the diagonal
        X[s:s + 500, 0], X[s:s + 500, 1] = V.real, V.imag

    g = g_all[:, :N_ANT]
    M = np.isfinite(g) & (np.abs(g) > 0)                    # flagged antennas: NaN or zero gain
    Y = np.nan_to_num(np.stack([g.real, g.imag], 1)).astype(np.float32)
    X = np.nan_to_num(X)
    fv.close()
    fg.close()
    np.savez(CACHE, X=X, Y=Y, M=M)
    print(f'Cached subset to {CACHE} in {time.time() - t0:.1f}s')

# Slice to the requested number of samples (default 20k)
if args.n_samples < len(X):
    X, Y, M = X[:args.n_samples], Y[:args.n_samples], M[:args.n_samples]
    print(f'Sliced dataset to first {len(X)} samples')

print('X', X.shape, '| Y', Y.shape, '| M', M.shape)

# Quick sanity checks on the subset
g = Y[:, 0] + 1j * Y[:, 1]
V = X[:, 0] + 1j * X[:, 1]
print('mean |g|:', np.abs(g).mean().round(3), '| std |g|:', np.abs(g).std().round(3))
print('antenna 0 gain fixed to 1 in every sample?', bool(np.allclose(g[:, 0], 1, atol=1e-4)))
print(f'usable antennas per sample (of {N_ANT}):', M.sum(1).mean().round(2))
print('Hermitian (V_ij = conj V_ji)?', bool(np.allclose(V, V.conj().transpose(0, 2, 1), atol=1e-2)))
print('NaNs:', bool(np.isnan(X).any() or np.isnan(Y).any()))

# ---------------------------------------------------------------------------
# 2. Splits and global training-set input scaling
# ---------------------------------------------------------------------------
n = len(X)
order = np.random.default_rng(SEED + 1).permutation(n)
n_train, n_val = int(0.8 * n), int(0.1 * n)
splits = {
    'train': order[:n_train],
    'val': order[n_train:n_train + n_val],
    'test': order[n_train + n_val:],
}

# Compute a single global scale from training off-diagonal visibilities
# (avoids erasing per-sample gain amplitude scale)
off_i, off_j = np.triu_indices(N_ANT, k=1)
TRAIN_SCALE = float(np.std(X[splits['train']][:, :, off_i, off_j]))
if TRAIN_SCALE < 1e-6:
    TRAIN_SCALE = 1.0
print('global train off-diagonal std:', round(TRAIN_SCALE, 6))


def to_tensors(ids):
    x = torch.from_numpy(X[ids]).to(DEVICE) / TRAIN_SCALE
    return x, torch.from_numpy(Y[ids]).to(DEVICE), torch.from_numpy(M[ids]).to(DEVICE)


data = {part: to_tensors(ids) for part, ids in splits.items()}
print({part: len(ids) for part, ids in splits.items()})

rng = np.random.default_rng(0)
iu = np.triu_indices(N_ANT, 1)
G = g[:, :, None] * g.conj()[:, None, :]
a, b = rng.integers(0, len(g), 2000), rng.integers(0, len(g), 2000)


def similarity(V_):
    s = V_[:, iu[0], iu[1]]
    s = s / (np.linalg.norm(s, axis=1, keepdims=True) + 1e-12)
    return np.abs((s[a] * s[b].conj()).sum(1)).mean().round(3)


print('raw V_obs            :', similarity(V))
print('divide   (sky = V*G) :', similarity(V * G))
print('multiply (sky = V/G) :', similarity(V / np.where(np.abs(G) > 1e-6, G, 1)))
d_diag = X[:, :, np.arange(N_ANT), np.arange(N_ANT)]
print('nonzero diagonal fraction:', (d_diag != 0).mean())

# ---------------------------------------------------------------------------
# 3. Model and losses
# ---------------------------------------------------------------------------
# Strictly upper triangle (offset=1) drops noisy/zero autocorrelation diagonals
TRI_I, TRI_J = torch.triu_indices(N_ANT, N_ANT, offset=1, device=DEVICE)
print('kept cross-correlations per sample:', len(TRI_I), '(complex) ->', 3 * len(TRI_I), 'real+logmag inputs')


def upper_triangle_logpolar(x):
    """Extract [Re(V_ij), Im(V_ij), log(|V_ij| + 1e-6)] for i < j."""
    re = x[:, 0, TRI_I, TRI_J]
    im = x[:, 1, TRI_I, TRI_J]
    log_amp = torch.log(torch.sqrt(re.square() + im.square() + 1e-12) + 1e-6)
    return torch.cat([re, im, log_amp], dim=1)


class PreNormResBlock(nn.Module):
    def __init__(self, hidden, dropout=0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.block(x)


class LogPolarResMLP(nn.Module):
    def __init__(self, n=N_ANT, hidden=HIDDEN, num_blocks=args.num_blocks, dropout=args.dropout):
        super().__init__()
        self.n = n
        in_dim = 3 * len(TRI_I)
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([PreNormResBlock(hidden, dropout) for _ in range(num_blocks)])
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 2 * n),
        )

    def forward(self, x):  # (b, 2, n, n) -> (b, 2, n), same layout as Y
        h = self.in_proj(upper_triangle_logpolar(x))
        for blk in self.blocks:
            h = blk(h)
        delta = self.head(h).view(-1, 2, self.n)
        # Predict residual around g = 1 + 0j so initial predictions start near unity
        base = torch.zeros_like(delta)
        base[:, 0, :] = 1.0
        return base + delta


BI, BJ = torch.triu_indices(N_ANT, N_ANT, 1, device=DEVICE)


def to_c(z):
    return torch.complex(z[:, 0], z[:, 1])


def gain_loss(pred, y, mask):
    """Gain MSE after removing the global phase, which the data cannot determine."""
    gp, gt, w = to_c(pred), to_c(y), mask.float()
    phase = torch.angle((gp * gt.conj() * w).sum(1, keepdim=True)).detach()
    return (((gp * torch.exp(-1j * phase) - gt).abs().square()) * w).sum() / w.sum().clamp_min(1)


def pair_loss(pred, y, mask):
    """MSE on every gain product g_i conj(g_j); the global phase cancels."""
    gp, gt = to_c(pred), to_c(y)
    valid = (mask[:, BI] & mask[:, BJ]).float()
    err = (gp[:, BI] * gp[:, BJ].conj() - gt[:, BI] * gt[:, BJ].conj()).abs().square()
    return (err * valid).sum() / valid.sum().clamp_min(1)


model = LogPolarResMLP().to(DEVICE)
print('parameters:', sum(p.numel() for p in model.parameters()))

# ---------------------------------------------------------------------------
# 4. Train
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, part):
    model.eval()
    x, y, m = data[part]
    pred = torch.cat([model(x[s:s + 1024]) for s in range(0, len(x), 1024)])
    return {'gain': gain_loss(pred, y, m).item(), 'pair': pair_loss(pred, y, m).item()}


zero_ref = {
    part: {
        'gain': gain_loss(torch.zeros_like(data[part][1]), *data[part][1:]).item(),
        'pair': pair_loss(torch.zeros_like(data[part][1]), *data[part][1:]).item(),
    }
    for part in ('val', 'test')
}
print('predict-zeros reference:', zero_ref)

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=args.weight_decay)
warmup_epochs = min(5, max(1, EPOCHS // 10))
if EPOCHS > warmup_epochs:
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS - warmup_epochs)
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
    )
else:
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

history = {'train': [], 'val': []}
best_error, best_epoch, best_state = float('inf'), 0, None
x_tr, y_tr, m_tr = data['train']

for epoch in range(EPOCHS):
    model.train()
    perm = torch.randperm(len(x_tr), device=DEVICE)
    total = 0.0
    for s in range(0, len(perm), BATCH_SIZE):
        b = perm[s:s + BATCH_SIZE]
        pred = model(x_tr[b])
        loss = gain_loss(pred, y_tr[b], m_tr[b]) + pair_loss(pred, y_tr[b], m_tr[b])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item() * len(b)
    scheduler.step()
    val = evaluate(model, 'val')
    history['train'].append(total / len(perm))
    history['val'].append(val)
    if val['pair'] < best_error:
        best_error, best_epoch = val['pair'], epoch + 1
        best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    if epoch == 0 or (epoch + 1) % 10 == 0:
        lr_now = optimizer.param_groups[0]['lr']
        print(f'epoch {epoch + 1:3}/{EPOCHS}  lr {lr_now:.2e}  train {total / len(perm):.4f}  '
              f'val gain {val["gain"]:.4f}  pair {val["pair"]:.4f}', flush=True)

model.load_state_dict(best_state)
test = evaluate(model, 'test')
results = pd.DataFrame({args.exp_name: test, 'predict zeros': zero_ref['test']}).T
print('best epoch:', best_epoch)
print(results)
results.to_csv(RESULTS_DIR / 'test_metrics.csv')

hist_df = pd.DataFrame({
    'epoch': np.arange(1, EPOCHS + 1),
    'train_loss': history['train'],
    'val_gain': [h['gain'] for h in history['val']],
    'val_pair': [h['pair'] for h in history['val']],
})
hist_df.to_csv(RESULTS_DIR / 'history.csv', index=False)
torch.save(best_state, RESULTS_DIR / 'best_model.pt')

# ---------------------------------------------------------------------------
# 5. Learning curves and example gains (using best_state)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))
axes[0].plot(history['train'])
axes[0].set_title('Training objective (gain + pair)')
for ax, metric in zip(axes[1:], ('gain', 'pair')):
    ax.plot([h[metric] for h in history['val']], label=args.exp_name)
    ax.axhline(zero_ref['val'][metric], color='gray', ls='--', label='predict zeros')
    ax.set_title(f'Validation {metric} MSE')
    ax.legend()
for ax in axes:
    ax.set_xlabel('Epoch')
    ax.set_yscale('log')
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'learning_curves.png', dpi=150)
plt.close()


@torch.no_grad()
def aligned_gains_test(ids):
    x, y, m = data['test'][0][ids], data['test'][1][ids], data['test'][2][ids]
    gp, gt = to_c(model.eval()(x)), to_c(y)
    phase = torch.angle((gp * gt.conj() * m).sum(1, keepdim=True))
    return (gp * torch.exp(-1j * phase)).cpu().numpy(), gt.cpu().numpy()


pred, true = aligned_gains_test(slice(0, 4))
fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
for k, ax in enumerate(axes):
    for t, p in zip(true[k], pred[k]):          # line from each true gain to its prediction
        ax.plot([t.real, p.real], [t.imag, p.imag], color='gray', lw=0.8, alpha=0.6)
    ax.scatter(true[k].real, true[k].imag, s=25, label='true')
    ax.scatter(pred[k].real, pred[k].imag, s=25, label='pred')
    ax.set_title(f'test sample {splits["test"][k]}')
    ax.set_aspect('equal', adjustable='datalim')
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'test_gains_scatter.png', dpi=150)
plt.close()


@torch.no_grad()
def aligned_gains(part, ids):
    x, y, m = data[part][0][ids], data[part][1][ids], data[part][2][ids]
    gp, gt = to_c(model.eval()(x)), to_c(y)
    phase = torch.angle((gp * gt.conj() * m).sum(1, keepdim=True))   # remove global phase
    return (gp * torch.exp(-1j * phase)).cpu().numpy(), gt.cpu().numpy()


part, k = 'train', 0                       # k-th sample of the training split
pred, true = aligned_gains(part, [k])
pred, true = pred[0], true[0]

fig, ax = plt.subplots(figsize=(5, 5))
for t, p in zip(true, pred):               # line from each true gain to its prediction
    ax.plot([t.real, p.real], [t.imag, p.imag], color='gray', lw=0.8, alpha=0.6)
ax.scatter(true.real, true.imag, s=30, label='true')
ax.scatter(pred.real, pred.imag, s=30, label='pred')
for a_idx, (t, p) in enumerate(zip(true, pred)):
    ax.annotate(str(a_idx), (t.real, t.imag), fontsize=8, xytext=(3, 3), textcoords='offset points')
ax.set_title(f'{part} sample {splits[part][k]}  |  gain MSE {np.mean(np.abs(pred - true)**2):.3f}')
ax.set_xlabel('Re(g)')
ax.set_ylabel('Im(g)')
ax.set_aspect('equal', adjustable='datalim')
ax.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'train_sample_0_gains.png', dpi=150)
plt.close()

CONVENTION = 'multiply'   # 'multiply': X = g_i conj(g_j) V_sky  |  'divide': X = V_sky / (g_i conj(g_j))
k = int(splits['test'][0])          # which sample to plot (index into the full dataset)
NPIX = 128

if POS.exists():
    # Read this one sample with ALL antennas (the cache only has N_ANT, too few for a useful image)
    with h5py.File(SRC / 'cs163_vis.h5', 'r') as fv, h5py.File(SRC / 'cs163_gains.h5', 'r') as fg:
        vis, gains = largest_dataset(fv), largest_dataset(fg)
        g = to_complex(squeeze(gains[k:k + 1]))[0]
        K = len(g)
        raw = to_complex(squeeze(vis[k:k + 1]))[0]
        if raw.shape == (K, K):
            V = raw
        else:                                                   # one value per baseline
            B, ants = len(raw), {}
            for f in (fv, fg):
                f.visititems(lambda name, d: ants.update({name: d[()]}) if isinstance(d, h5py.Dataset)
                             and d.shape == (B,) and np.issubdtype(d.dtype, np.integer) else None)
            if len(ants) == 2:
                a1, a2 = (ants[name] for name in sorted(ants))
                _, idx = np.unique(np.concatenate([a1, a2]), return_inverse=True)
                a1, a2 = idx[:B], idx[B:]
            else:
                a1, a2 = np.triu_indices(K)
            V = np.zeros((K, K), np.complex64)
            V[a2, a1] = raw.conj()
            V[a1, a2] = raw

    ok = np.isfinite(g) & (np.abs(g) > 0)
    valid = ok[:, None] & ok[None, :]
    G = np.where(valid, np.outer(g, g.conj()), 1)
    V_uncal = np.where(valid, np.nan_to_num(V), 0)
    V_cal = np.where(valid, V_uncal / G if CONVENTION == 'multiply' else V_uncal * G, 0)

    # Dirty image: I(l, m) = Re sum_ij V_ij exp(+2 pi i (u_ij l + v_ij m)), autocorrelations left out
    pos = np.load(POS)
    assert len(pos) == K, f'{len(pos)} antenna positions but {K} antennas in the data'
    u = pos[:, None, 0] - pos[None, :, 0]
    v = pos[:, None, 1] - pos[None, :, 1]
    use = valid & ~np.eye(K, dtype=bool)
    px = np.linspace(-1, 1, NPIX)
    El = np.exp(2j * np.pi * u[use][:, None] * px).astype(np.complex64)     # (baselines, l)
    Em = np.exp(2j * np.pi * v[use][:, None] * px).astype(np.complex64)     # (baselines, m)
    L, Mm = np.meshgrid(px, px)
    horizon = L**2 + Mm**2 > 1

    def dirty_image(Z):
        img = ((Em * Z[use][:, None]).T @ El).real / use.sum()             # rows = m, cols = l
        return np.where(horizon, np.nan, img)

    # Plot: amplitude, phase and image for uncalibrated vs calibrated
    fig, axes = plt.subplots(3, 2, figsize=(11, 15))
    for col, (Z, name) in enumerate([(V_uncal, 'Uncalibrated'), (V_cal, 'Calibrated')]):
        off = np.abs(Z[~np.eye(K, dtype=bool)])
        im = axes[0, col].imshow(np.abs(Z), cmap='viridis', vmax=np.percentile(off, 99))
        axes[0, col].set_title(f'{name} visibility amplitude |V_ij|')
        axes[0, col].set_xlabel('antenna j')
        axes[0, col].set_ylabel('antenna i')
        fig.colorbar(im, ax=axes[0, col], label='|V|')

        im = axes[1, col].imshow(np.angle(Z), cmap='twilight', vmin=-np.pi, vmax=np.pi)
        axes[1, col].set_title(f'{name} visibility phase arg(V_ij)')
        axes[1, col].set_xlabel('antenna j')
        axes[1, col].set_ylabel('antenna i')
        fig.colorbar(im, ax=axes[1, col], label='phase (rad)')

        im = axes[2, col].imshow(dirty_image(Z), origin='lower', extent=[-1, 1, -1, 1], cmap='inferno')
        axes[2, col].set_title(f'{name} dirty image (inverse Fourier transform)')
        axes[2, col].set_xlabel('l (east, direction cosine)')
        axes[2, col].set_ylabel('m (north, direction cosine)')
        fig.colorbar(im, ax=axes[2, col], label='intensity (arb. units)')

    fig.suptitle(f'Sample {k}  |  convention: {CONVENTION}', fontsize=14)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f'dirty_image_sample_{k}.png', dpi=150)
    plt.close()
else:
    print(f'Skipping dirty image plot: {POS} not found')
