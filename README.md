# CS 163 — Learning antenna gains from visibilities

Final project for CS 163. Each antenna in the Long Wavelength Array multiplies the signal by an unknown complex gain. A visibility between two antennas is corrupted by both gains. The code here predicts those gains from the visibility matrix, then checks the prediction against the true gains and against the dirty image.

Aman Burman, Pranit Gunjal, Michael Girma, and Tyler Gatewood.

Data and checkpoints are not in this repo. Notebooks that start with `from google.colab import drive` run in Colab. The two `.py` files run on the Caltech HPC cluster.

## Layout

| Path | What it does |
|---|---|
| `Aman Notebooks/Aman_Viz.ipynb` | Antenna layout, \((u,v)\) coverage, and dirty images from the Drive tensors. Uses `pyuvdata`. |
| `Aman Notebooks/Data_Generation_Aman.ipynb` | Reads the uvfits/calfits data, plots calibrated skies and random gains, and builds the tensor datasets. |
| `Aman Notebooks/MLP_Final.ipynb` | Runs grid test and tests the chosen model on the dataset. |
| `Pranit Notebooks/GnnCAL.ipynb` | Blind gain graph network. Antennas are nodes, baselines are edges, and the network corrects a rank-1 start. Copies `cs163_tensors` off Drive. |
| `Pranit Notebooks/random_cross_model.py` | Wide MLP on the full 214-antenna cross dataset (`cs163_vis.h5`, `cs163_gains.h5`). Gain loss plus product loss, with on-the-fly gain re-drawing. |
| `michael_notebooks/MG_AntennaMLP_Pipeline.ipynb` | Colab training pipeline for AntennaMLP: train, plot predicted gains, and compare dirty images. |
| `michael_notebooks/Michael's_copy_of_naive_mlp_cross_first10.ipynb` | Subsets of the Albert cross data. Flat MLP and a shared AntennaMLP (row, column, diagonal amplitude, index encoding), plus a shared-sky StEFCal baseline. |
| `Tyler_Loss_Function_Testing.ipynb` | Restores saved curves for validation gain, pair, and image loss. |
| `Tyler_resmlp_logpolar_cross_pair_loss.py` | Pre-norm residual MLP. Input is the strict upper triangle as real part, imaginary part, and log amplitude. Trains with gain loss plus pair loss. |

## Data

Shared Drive folders live under `MyDrive/CS 163/`. If a folder was shared with you but does not show up there, add a shortcut.

| Folder | Contents | Used by |
|---|---|---|
| `cs163_data/` | Original `.uvfits` and `.calfits` files | `Aman_Viz`, `Data_Generation_Aman` |
| `cs163_tensors/` | Original dataset as tensors (`X`, `Y`, `M`, `S`) | `Aman_Viz`, `Data_Generation_Aman`, `GnnCAL` |
| `cs163_calibrated/` | `X_calibrated.npy` | `Aman_Viz`, `Data_Generation_Aman` |
| `cs163_random_data/` | Random-sky `.uvfits` and `.calfits` files | `Aman_Viz`, `Data_Generation_Aman` |
| `Albert Dataset Tensors/` | Random-sky dataset as tensors (`X`, `Y`, `M`, `S`) | `Data_Generation_Aman` |

The HPC scripts read the 200k cross-stamped set from:

```
/groups/mlprojects/radio-interferometry/data/cs163_random_data_cross_200k/
```

That directory has `cs163_vis.h5` and `cs163_gains.h5`.

## Running

**Colab.** Open a notebook, run the Drive mount cell, and leave the data under `MyDrive/CS 163/` as in the table. `Aman_Viz` and `Data_Generation_Aman` install `pyuvdata`. The training notebooks need PyTorch, which Colab already has.

**HPC, residual MLP.** From this repo, with the HDF5 files on the path above:

```bash
python Tyler_resmlp_logpolar_cross_pair_loss.py --n-ant 25 --n-samples 20000
```

`--n-ant` is how many antennas are kept (default 25). Results and `config.json` go to `~/cs_163/results/<run id>/`. A subset cache goes to `~/cs_163/cache/cross_first<N>.npz`. Antenna positions are read from `~/cs_163/cs163_tensors_sim/antpos_wavelengths.npy`.

**HPC, full-array MLP.** The first argument is the Slurm job id, used only in the run name:

```bash
python "Pranit Notebooks/random_cross_model.py" "$SLURM_JOB_ID"
```

Loss curves, checkpoints, and the run summary are written under `/groups/mlprojects/radio-interferometry/models/`.

## What stays out of git

`.gitignore` blocks visibilities, gains, tensors, and checkpoints (`.uvfits`, `.calfits`, `.npy`, `.npz`, `.pt`, `.pth`, `.ckpt`), plus generated images. Put figures you want in the repo in `figures/`.
