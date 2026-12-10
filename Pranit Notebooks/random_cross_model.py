import json
import sys
import time
from datetime import datetime
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')                                      # no display on the cluster
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from tqdm import tqdm

DATA_DIR = Path('/groups/mlprojects/radio-interferometry/data/cs163_random_data_cross_200k')
MODEL_DIR = Path('/groups/mlprojects/radio-interferometry/models')
NUM_ANTENNAS = 214
HIDDEN_SIZE = 40_000
LEARNING_RATE = 5e-7
BATCH_SIZE = 256
NUM_EPOCHS = 200
SAVE_EVERY = 10                                            # epochs between log lines, checkpoints and plot updates
SEED = 17
AUGMENT = True                                             # gain re-drawing + random conjugation on every train batch

torch.manual_seed(SEED)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
JOB_ID = sys.argv[1] if len(sys.argv) > 1 else 'local'    # SLURM job id passed from the sbatch script
RUN_NAME = f'mlp_h{HIDDEN_SIZE}_random_cross_200k_samples_lower_lr{"_regain" if AUGMENT else ""}_job{JOB_ID}'
for d in ('loss_curves', 'model_files', 'json_results'):
    (MODEL_DIR / d).mkdir(parents=True, exist_ok=True)
CURVES = MODEL_DIR / 'loss_curves' / f'{RUN_NAME}_losses'  # .npz and .png
CKPT = {k: MODEL_DIR / 'model_files' / f'{RUN_NAME}_{k}.pt' for k in ('latest', 'last', 'best')}
SUMMARY = MODEL_DIR / 'json_results' / f'{RUN_NAME}_run.json'


def log(*args):
    tqdm.write(' '.join([f'[job {JOB_ID}]', *map(str, args)]))


log('run name:', RUN_NAME)

# ---------------------------------------------------------------- Data: load, split 80/10/10, scale
with h5py.File(DATA_DIR / 'cs163_vis.h5', 'r') as f:
    all_vis = f['vis'][:].view(np.float32)                 # (samples, 2 * num_baselines): re/im of every baseline
with h5py.File(DATA_DIR / 'cs163_gains.h5', 'r') as f:
    all_gains = f['gains'][:].astype(np.complex64)         # (samples, NUM_ANTENNAS) complex
num_samples, num_inputs = all_vis.shape
num_train, num_val = int(.8 * num_samples), int(.1 * num_samples)
splits = np.split(np.random.default_rng(SEED).permutation(num_samples), [num_train, num_train + num_val])
VIS_SCALE = float(all_vis[splits[0][:10_000]].std(dtype=np.float64))  # one global scale from 10k random train samples
(train_vis, train_gains), (val_vis, val_gains), (test_vis, test_gains) = [
    (torch.from_numpy(all_vis[ids]).to(DEVICE) / VIS_SCALE, torch.from_numpy(all_gains[ids]).to(DEVICE))
    for ids in splits]
del all_vis, all_gains
log('samples:', num_samples)

# ---------------------------------------------------------------- Model and losses
model = nn.Sequential(
    nn.Linear(num_inputs, HIDDEN_SIZE), nn.ReLU(),
    nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE), nn.ReLU(),
    nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE), nn.ReLU(),
    nn.Linear(HIDDEN_SIZE, 2 * NUM_ANTENNAS),
).to(DEVICE)


def predict_gains(vis):
    """Network output -> complex gains (batch, NUM_ANTENNAS)."""
    return torch.view_as_complex(model(vis).view(-1, NUM_ANTENNAS, 2))


def losses(pred, true):
    """(gain loss, product loss) as a length-2 tensor."""
    # Gain loss: the data can't pin down a global phase, so rotate the prediction to best match the truth first
    phase = torch.angle((pred * true.conj()).sum(1, keepdim=True)).detach()
    gain = (pred * torch.exp(-1j * phase) - true).abs().square().mean()
    # Product loss: g_i conj(g_j) for every antenna pair; the global phase cancels here
    outer = lambda g: g[:, :, None] * g.conj()[:, None, :]
    product = (outer(pred) - outer(true)).abs().square().mean()
    return torch.stack([gain, product])


@torch.no_grad()
def evaluate(vis, gains, chunk=1024):
    model.eval()
    total = sum(losses(predict_gains(vis[i:i + chunk]), gains[i:i + chunk]) * len(vis[i:i + chunk])
                for i in range(0, len(vis), chunk))
    gain, product = (total / len(vis)).tolist()
    return {'gain': gain, 'product': product}


# ---------------------------------------------------------------- Augmentation
# Data follow V_ij = g_i conj(g_j) S_ij. With known training gains the clean sky is S = V / (g_i conj(g_j)),
# so every sky can be given the gains of another sample: a new, physically valid example each batch.
# Visibilities are stored one per baseline (autos included), assumed in row-major upper-triangle order.
BL_I, BL_J = torch.triu_indices(NUM_ANTENNAS, NUM_ANTENNAS, device=DEVICE)
assert len(BL_I) == num_inputs // 2, f'{num_inputs // 2} baselines, expected {len(BL_I)} for {NUM_ANTENNAS} antennas'


def regain(vis, gains, perm=None):
    """Give every sky in the batch the gains of another random sample in the batch."""
    v = torch.view_as_complex(vis.view(len(vis), -1, 2))
    g_old = gains[:, BL_I] * gains[:, BL_J].conj()
    ok = g_old.abs() > 1e-3                                # skip baselines where dividing out the gains is unstable
    sky = v / g_old.masked_fill(~ok, 1) * ok
    new_gains = gains[torch.randperm(len(vis), device=DEVICE) if perm is None else perm]
    v_new = new_gains[:, BL_I] * new_gains[:, BL_J].conj() * sky
    return torch.view_as_real(v_new).reshape(len(vis), -1), new_gains


def conjugate(vis, gains):
    """Conjugate V and g together for a random half of the batch (sky mirrored through the centre, still valid)."""
    flip = torch.rand(len(vis), device=DEVICE) < 0.5
    sign = torch.tensor([1.0, -1.0], device=DEVICE)
    vis = torch.where(flip[:, None, None], vis.view(len(vis), -1, 2) * sign, vis.view(len(vis), -1, 2))
    return vis.view(len(vis), -1), torch.where(flip[:, None], gains.conj(), gains)


# Sanity check: re-drawing with each sample's own gains must give back the original input
_same, _ = regain(train_vis[:64], train_gains[:64], perm=torch.arange(64, device=DEVICE))
log('regain sanity check (should be ~0):', (_same - train_vis[:64]).abs().max().item())


# ---------------------------------------------------------------- Loss curves
def save_losses():
    """Write the loss arrays (.npz) and the train-vs-val loss plot; safe to call mid-training."""
    arrays = {k: np.array([h[k] for h in history]) for k in history[0]}
    np.savez(CURVES.with_suffix('.npz'), **arrays)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, kind in zip(axes, ['gain', 'product']):
        for split in ('train', 'val'):
            ax.plot(arrays['epoch'], arrays[f'{split}_{kind}'], label=f'{split} {kind}')
        ax.axvline(best_epoch, color='gray', linestyle='--', linewidth=1, label=f'best epoch ({best_epoch})')
        ax.set(yscale='log', xlabel='epoch', ylabel=f'{kind} loss', title=f'{kind} loss')
        ax.grid(True, which='both', alpha=0.3)
        ax.legend()
    fig.suptitle(RUN_NAME)
    fig.tight_layout()
    fig.savefig(CURVES.with_suffix('.png'), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- Train
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, foreach=False)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
best_val_loss, best_epoch, best_weights = float('inf'), 0, None
history = []
train_start = time.time()

log('started training')
progress = tqdm(range(1, NUM_EPOCHS + 1), desc=f'job {JOB_ID} epochs')
for epoch in progress:
    model.train()
    train_sum = torch.zeros(2, device=DEVICE)              # accumulated on GPU to avoid a sync every step
    for batch in torch.randperm(num_train, device=DEVICE).split(BATCH_SIZE):
        vis, gains = train_vis[batch], train_gains[batch]
        if AUGMENT:                                        # val/test are never augmented
            vis, gains = conjugate(*regain(vis, gains))
        batch_losses = losses(predict_gains(vis), gains)
        optimizer.zero_grad()
        batch_losses.sum().backward()
        optimizer.step()
        train_sum += batch_losses.detach() * len(batch)
    train_gain, train_product = (train_sum / num_train).tolist()
    val = evaluate(val_vis, val_gains)
    history.append({'epoch': epoch, 'lr': scheduler.get_last_lr()[0],
                    'train_gain': train_gain, 'train_product': train_product,
                    'val_gain': val['gain'], 'val_product': val['product']})
    scheduler.step()

    if val['gain'] < best_val_loss:
        best_val_loss, best_epoch = val['gain'], epoch
        best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    stats = {k: f'{v:.4f}' for k, v in history[-1].items() if k not in ('epoch', 'lr')}
    progress.set_postfix(stats)
    if epoch == 1 or epoch % SAVE_EVERY == 0:
        log(f'epoch {epoch:3}/{NUM_EPOCHS} ', *(f'{k} {v}' for k, v in stats.items()))
    if epoch % SAVE_EVERY == 0:
        torch.save(model.state_dict(), CKPT['latest'])
        save_losses()                                      # keep the plot current in case the job dies

train_seconds = time.time() - train_start
save_losses()

last_test = evaluate(test_vis, test_gains)
torch.save(model.state_dict(), CKPT['last'])
model.load_state_dict(best_weights)
best_test = evaluate(test_vis, test_gains)
torch.save(best_weights, CKPT['best'])
log('last epoch test:', last_test)
log(f'best epoch ({best_epoch}) test:', best_test)

# ---------------------------------------------------------------- Save run summary
with open(SUMMARY, 'w') as f:
    json.dump({
        'run_name': RUN_NAME,
        'slurm_job_id': JOB_ID,
        'finished_at': datetime.now().isoformat(timespec='seconds'),
        'train_seconds': train_seconds,
        'device': str(DEVICE),
        'data_dir': str(DATA_DIR),
        'vis_scale': VIS_SCALE,                            # divide inputs by this at inference time
        'model': {
            'architecture': str(model),
            'num_parameters': sum(p.numel() for p in model.parameters()),
            'num_inputs': num_inputs,
            'num_antennas': NUM_ANTENNAS,
            'hidden_size': HIDDEN_SIZE,
        },
        'hyperparameters': {
            'learning_rate': LEARNING_RATE,
            'batch_size': BATCH_SIZE,
            'num_epochs': NUM_EPOCHS,
            'seed': SEED,
            'optimizer': 'Adam',
            'scheduler': 'CosineAnnealingLR',
            'loss': 'gain_loss + product_loss',
            'augment': 'regain + conjugate' if AUGMENT else None,
        },
        'split': {'train': num_train, 'val': num_val, 'test': len(test_vis)},
        'best_epoch': best_epoch,
        'best_val_gain': best_val_loss,
        'test_last_epoch': last_test,
        'test_best_epoch': best_test,
        'checkpoints': {k: str(CKPT[k]) for k in ('last', 'best')},
        'history': history,
    }, f, indent=2)
log('saved run summary to', SUMMARY)
