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

## Phase 2: STEVE on DAVIS 2017 (unsupervised, 480p)

| Model | Test set | FG-ARI | mBO |
|---|---|---|---|
| Final epoch (reported) | val, 30 videos (323 clips) | 6.60 | 16.83 |
| Lowest held-out loss (epoch 98) | same | 8.40 | 18.56 |

- Training: 50 videos from the train split; the other 10 were used for the held-out loss.
- Test: the val split, because Test-Dev ground-truth masks are not available to me.
- Frames resized to 128×128, then 64×64 for the model.
- 11 slots, batch size 24, 625 epochs × 48 steps (30,000 steps), LR warm-up 5000, temperature annealing 10,000, 2 × Tesla T4.
- Metrics are averaged over 6-frame clips. mBO matches each object over the whole clip.
- The final model is reported because the held-out loss was lowest while the schedules were still running. Its later rise suggests overfitting.

### How to run
Run `davis_phase2.ipynb` on Kaggle with `EPOCHS_OVERRIDE = None`, then run `davis-final-eval.ipynb` with that run's output attached.

### Sample segmentations
Each image shows: input frame, ground-truth masks, predicted segments.

![sample 1](samples_davis/samples_final/00000000.png)
![sample 2](samples_davis/samples_final/00000001.png)
![sample 3](samples_davis/samples_final/00000002.png)
