# Object-centric learning with developmental constraints

## Phase 1: STEVE on MOVi-A

Code: the authors’ implementation, https://github.com/singhgautam/steve (branch `evaluate`).

### Result

| Model | Dataset | Test videos | FG-ARI |
|---|---|---|---|
| STEVE, 64×64 | MOVi-A | 100 (validation split) | 59.18 |

### Training configuration

| Setting | Value |
|---|---|
| Training videos | 700 (of 1000 downloaded) |
| Input size | 64×64 (downloaded at 128×128) |
| Slots | 11 |
| Batch size | 24 |
| Epochs | 130 (233 steps each, about 30,000 steps) |
| LR warm-up steps | 5000 (default: 30,000) |
| Temperature annealing steps | 10,000 (default: 30,000) |
| Hardware | Kaggle, 2 × Tesla T4 |
| Run time | about 5 hours |

All other settings are the repository defaults. The schedules were shortened and only part of the training set was used because of Kaggle resource limits. The evaluated checkpoint is the one with the lowest loss (epoch 130).

### How to run

On a GPU machine with PyTorch, TensorFlow and TensorFlow Datasets installed (Kaggle has them), with internet access:

    bash run_phase1.sh

The script clones STEVE, downloads the data, trains and evaluates.
