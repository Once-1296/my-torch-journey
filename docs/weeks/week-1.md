# Week 1: PyTorch basics

From raw tensors to a working classifier, each module replacing a hand-written piece with the PyTorch built-in.

## Module 1: tensors and autograd

**Files:** `week_1/module_1/tutorial.py`, `test.py`

- `tutorial.py`: tensors, `requires_grad=True`, a dot-product forward pass, a squared-error loss, `loss.backward()`
  and reading `.grad`.
- `test.py`: **linear regression by hand.** 100 points from $y = 3x + 2 + \varepsilon$, one weight and one bias as
  leaf tensors, MSE, and 10,000 steps of manual gradient descent:

```python
mse = torch.mean((Y - (X * W + b)) ** 2)
mse.backward()
with torch.no_grad():
    W -= learning_rate * W.grad
    b -= learning_rate * b.grad
    W.grad.zero_(); b.grad.zero_()     # gradients accumulate otherwise
```

**Takeaways:** updates happen under `torch.no_grad()` so they aren't recorded in the graph; gradients accumulate
until zeroed; the learning rate was lowered to 0.005 so the updates don't overcorrect. The fit recovers
$w \approx 3$, $b \approx 2$.

## Module 2: `nn.Module`, `DataLoader`, optimisers

**File:** `week_1/module_2/test.py`

The same regression with the library pieces: `TensorDataset` + `DataLoader(batch_size=10, shuffle=True)`, a
`LinearRegressionModel(nn.Module)` wrapping `nn.Linear(1, 1)`, `nn.MSELoss`, and `torch.optim.SGD`. The canonical
loop appears for the first time:

```python
y_pred = model(x_batch)
loss = loss_fn(y_pred, y_batch)
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

**Takeaways:** `model.parameters()` is how the optimiser knows what to update; `.item()` to log a loss without
holding on to the graph; mini-batches make each epoch many small steps.

## Module 3: real image data

**File:** `week_1/module_3/test.py`

FashionMNIST through `torchvision.datasets` with `transforms.ToTensor()` (0-255 → 0.0-1.0), a `DataLoader` of
batches `[32, 1, 28, 28]`, and a single-layer `Flatten → Linear(784, 10)` model run on one batch to check shapes.

## Module 4: a multi-layer classifier

**File:** `week_1/module_4/test.py`

`DeepFashionClassifier`: `Flatten → Linear(784, 128) → ReLU → Linear(128, 64) → ReLU → Linear(64, 10)` in an
`nn.Sequential`, `nn.CrossEntropyLoss` (which applies log-softmax itself, so the model outputs raw logits), Adam at
lr 0.005, 25 epochs, with loss and accuracy tracked per epoch (`argmax(dim=1)` vs labels).

**Takeaways:** `model.train()` before training; CrossEntropy expects logits, not probabilities; accuracy is counted
over samples, not batches.

## What the project got

The training loop that every later module and `pixel_flowers/train.py` still follow.
