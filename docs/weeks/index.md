# Weeks 1-5: the learning modules

The weekly modules are small, self-contained experiments. Each one teaches a piece the project needed, and from
week 3 on each module ends with a list of questions answered in an `ANSWER.md` next to the code, followed by review
notes that back every claim with a rerun and a number. These pages summarise each module and its findings.

| week | topic | the project got |
|---|---|---|
| [1](week-1.md) | tensors, autograd, `nn.Module`, `DataLoader`, an MLP | the training loop itself |
| [2](week-2.md) | `state_dict` save/load, a Tkinter "draw and classify" app | the app skeleton |
| [3](week-3.md) | CNNs, custom `Dataset`, transfer learning, BatchNorm/Dropout, reading curves | data loading, the dataset audit, the judge recipe |
| [4](week-4.md) | autoencoder, DCGAN, conditional GAN, GAN stabilisation | the generator design and every training trick |
| [5](week-5.md) | DDPM, classifier-free guidance, DDIM | the diffusion baseline, the guidance/truncation trade-off |

## Module layout

```
week_N/module_M/
  README.md          concepts, files, how to run, "Try / answer" questions
  ANSWER.md          the answers, then "Review notes (appended)"
  constants.py       every tunable number in one place
  model.py           network (+ training helpers)
  train_and_save.py  or train.py / experiments.py
  app.py             a GUI to try the model (weeks 2-3)
```

Outputs (grids, curves, checkpoints) go to `outputs/week_N_module_M/` (gitignored).

## Running a module

```bash
source .venv/bin/activate
cd week_4/module_4
python experiments.py && python plot.py
```

FashionMNIST and MNIST download on first use; weeks 3's flower modules need `data/raw/` (see
[Getting started](../getting-started.md#data)).

## Recurring lessons

- **Read trends, not single epochs.** Single evals swung ±10 points in several modules.
- **Count steps, not epochs**, when comparing runs on datasets of different sizes.
- **Measure what the eye can't**: judge accuracy is blind to collapse, so add variety; variety is blind to junk, so
  add FD.
- **One change per experiment, same seed.** And then distrust differences smaller than the seed-to-seed noise.
