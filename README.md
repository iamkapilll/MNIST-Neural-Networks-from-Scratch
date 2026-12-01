# MNIST Handwritten Digit Classifier — Neural Network from Scratch

A handwritten-digit classifier built with a Multi-Layer Perceptron (MLP)
implemented **entirely from scratch** in NumPy. No PyTorch, TensorFlow,
Keras, scikit-learn, JAX, autograd, or any other ML/DL framework is used.

**Current status: Phases 1–6 are complete.** The project loads and prepares
MNIST, trains a NumPy MLP with manual backpropagation and SGD, saves the best
validation checkpoint, and evaluates it on the held-out test set.

---

## 1. Project objective

Build and train an MLP for the MNIST digit dataset with:

- **784** input features (28 × 28 flattened images)
- At least one **ReLU** hidden layer (initially 128 neurons)
- **10** softmax output neurons
- Manually implemented forward propagation
- Manually implemented backpropagation
- **Cross-entropy** loss
- **Mini-batch SGD**
- Target: **≥ 95% test accuracy**

The goal is not only a working model but a complete, explainable
implementation of the underlying mathematics.

---

## 2. Allowed technologies

| Allowed | Prohibited |
| --- | --- |
| Python | PyTorch |
| NumPy | TensorFlow |
| Pandas | Keras |
| Matplotlib | scikit-learn |
| Python standard library | JAX |
| | Autograd |
| | Any pre-built ML/DL framework |

The neural network itself must be implemented manually. NumPy may be used
for array math only.

---

## 3. Project structure

```text
mnist-neural-network-from-scratch/
│
├── data/
│   └── mnist/                 # downloaded IDX .gz files
│
├── models/                    # saved NumPy model parameters
│
├── results/                   # generated figures and reports
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py         # Phase 1: download + IDX parsing
│   ├── preprocessing.py       # Phase 1: flatten, normalize, one-hot, split
│   ├── activations.py         # Phase 2: ReLU + softmax
│   ├── loss.py                # Phase 2: categorical cross-entropy
│   ├── neural_network.py      # Phases 2–3: MLP forward pass + gradients
│   ├── optimizer.py           # Phase 4: stochastic gradient descent
│   ├── model_io.py            # Phase 6: pickle-free NumPy model persistence
│   ├── metrics.py             # Phase 6: confusion matrix and class metrics
│   ├── train.py               # Phase 4: mini-batch training loop
│   └── evaluate.py            # Phase 6: held-out test evaluation
│
├── tests/
│   ├── __init__.py
│   ├── helpers.py             # synthetic IDX writers for tests
│   ├── test_activations.py
│   ├── test_loss.py
│   ├── test_neural_network.py
│   ├── test_backpropagation.py
│   ├── test_optimizer.py
│   ├── test_train.py
│   ├── test_model_io.py
│   ├── test_metrics.py
│   ├── test_evaluate.py
│   ├── test_data_loader.py
│   └── test_preprocessing.py
│
├── README.md
├── THEORY.md                  # written after the math is implemented
├── RESULTS.md                 # populated after training
├── requirements.txt
└── .gitignore
```

---

## 4. Installation

Python **3.10+** is required (the project was verified on Python 3.13).

### Windows (PowerShell)

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` contains only NumPy, Pandas, Matplotlib, and their
transitive dependencies.

---

## 5. Dataset download

The four original MNIST IDX files are downloaded automatically on the first
preprocessing run:

| File | Contents |
| --- | --- |
| `train-images-idx3-ubyte.gz` | 60,000 training images |
| `train-labels-idx1-ubyte.gz` | 60,000 training labels |
| `t10k-images-idx3-ubyte.gz` | 10,000 test images |
| `t10k-labels-idx1-ubyte.gz` | 10,000 test labels |

They are saved to `data/mnist/`. The downloader:

- skips files that already exist **and** pass validation;
- downloads through a temporary `.part` file, so a failed download never
  leaves a broken cache entry;
- checks the gzip stream, IDX magic number, header, and exact payload length;
- raises a clear error if the network or validation fails.

Source mirror: `https://ossci-datasets.s3.amazonaws.com/mnist/`
(a public mirror of the original LeCun MNIST files).

### IDX format

MNIST uses the IDX binary format. All integers are **big-endian** and the
files are gzip-compressed.

**Image file** (`*-images-idx3-ubyte.gz`):

```text
[ magic: 4 bytes ][ count: 4 ][ rows: 4 ][ cols: 4 ][ pixel bytes ... ]
magic = 0x00000803
```

Each image is `rows × cols` unsigned bytes in row-major order
(28 × 28 = 784 bytes).

**Label file** (`*-labels-idx1-ubyte.gz`):

```text
[ magic: 4 bytes ][ count: 4 ][ label bytes ... ]
magic = 0x00000801
```

Each label is one unsigned byte in `0..9`.

The magic number encodes the data type (`0x08` = unsigned byte) and the
number of dimensions (`3` for images, `1` for labels). The parser uses
`struct.unpack(">IIII", ...)` for images and `struct.unpack(">II", ...)` for
labels, then `np.frombuffer(...).reshape(...)` to build NumPy arrays.

---

## 6. Run preprocessing

From the project root:

```powershell
python -m src.preprocessing
```

This single command:

1. downloads any missing MNIST files (or validates cached files);
2. flattens images from `(N, 28, 28)` to `(N, 784)`;
3. scales pixels from `0..255` to `0.0..1.0` (`float32`);
4. splits the 60,000 training images into 55,000 train / 5,000 validation
   using `np.random.default_rng(42)`;
5. one-hot encodes labels to `(N, 10)`;
6. prints a dataset summary;
7. saves a 2 × 5 grid of sample digits to
   `results/sample_digits.png`.

Expected output shapes:

| Array | Shape | Dtype |
| --- | --- | --- |
| `X_train` | `(55000, 784)` | `float32` |
| `Y_train` | `(55000, 10)` | `float32` |
| `X_val` | `(5000, 784)` | `float32` |
| `Y_val` | `(5000, 10)` | `float32` |
| `X_test` | `(10000, 784)` | `float32` |
| `Y_test` | `(10000, 10)` | `float32` |

The test set is **never** used in the train/validation split, so it remains
a clean held-out set.

### Using the preprocessing API

```python
from src.preprocessing import prepare_datasets

bundle = prepare_datasets("data/mnist", val_size=5000, seed=42)
X_train, Y_train = bundle["X_train"], bundle["Y_train"]
```

---

## 7. Run the tests

```powershell
python -m unittest discover -s tests -t . -v
```

Tests use **small synthetic IDX files**, so they do **not** download MNIST
and run quickly. They cover:

- IDX image and label parsing (valid, wrong magic, truncated, trailing bytes);
- image/label shape and dtype;
- pixel normalization and range validation;
- flattening order;
- one-hot encoding and invalid labels;
- train/validation split sizes, disjointness, and seed reproducibility;
- cached downloads and download-failure cleanup;
- end-to-end `prepare_datasets` shapes and test-set isolation;
- ReLU, its derivative, and numerically stable batched softmax;
- categorical cross-entropy, batching, shape checks, and zero-probability safety;
- network dimensions, initialization, reproducibility, forward pass, and predictions;
- backpropagation shapes, batch averaging, finite values, unchanged parameters,
  and a central finite-difference gradient check;
- SGD parameter updates and invalid learning rates or gradients;
- mini-batch shuffling, incomplete final batches, training histories,
  reproducibility, and early stopping with best-weight restoration;
- safe model save/load and prediction equivalence;
- confusion matrices, per-class and macro metrics, zero-denominator handling,
  and batched evaluation.

---

## 8. Phase 2: neural network foundation

The network is a fully connected MLP with the architecture **784 → 128 →
10**: 784 normalized pixel values feed a configurable hidden layer (128
neurons by default), followed by 10 digit-class outputs. ReLU activates the
hidden layer, and numerically stable softmax converts output scores into
probabilities. Categorical cross-entropy measures the difference between
one-hot labels and predicted probabilities.

The hidden weights use He initialization, which is suited to ReLU. Output
weights use Xavier (Glorot) initialization. Both layers' biases start at
zero, and an optional seed makes initialization reproducible.

```python
import numpy as np
from src.neural_network import NeuralNetwork

network = NeuralNetwork(seed=42)
X_batch = np.zeros((4, 784), dtype=np.float32)
probabilities = network.forward(X_batch)  # shape: (4, 10)
predicted_digits = network.predict(X_batch)  # shape: (4,)
```

Phase 2 implemented inference. Phase 3 adds gradient calculations, described
below; neither phase updates weights or trains the model.

## 9. Phase 3: backpropagation and gradients

`NeuralNetwork.backward(y_true)` uses the values cached by the most recent
`forward(X)` call and one-hot target labels to calculate the gradient of the
batch-mean categorical cross-entropy. Call `forward` first with the same input
batch. A one-sample batch may use a target vector of shape `(10,)`; otherwise,
targets must have shape `(batch_size, 10)`.

For softmax followed by categorical cross-entropy, the output-layer error
simplifies to `(A2 - y_true) / batch_size`. The method propagates this error
through the output weights and the ReLU derivative to get the hidden-layer
gradients. It returns a dictionary with gradients matching the parameter
shapes:

| Key | Gradient shape |
| --- | --- |
| `W1` | `(784, 128)` |
| `b1` | `(1, 128)` |
| `W2` | `(128, 10)` |
| `b2` | `(1, 10)` |

```python
import numpy as np
from src.neural_network import NeuralNetwork

network = NeuralNetwork(seed=42)
X_batch = np.zeros((4, 784))
Y_batch = np.eye(10)[[3, 7, 2, 4]]
network.forward(X_batch)
gradients = network.backward(Y_batch)
print(gradients["W1"].shape)  # (784, 128)
```

`backward` only calculates gradients. Phase 4 uses these gradients to update
the network with SGD and train it in mini-batches.

## 10. Phase 4: SGD and mini-batch training

`SGD` updates each parameter using `parameter -= learning_rate * gradient`.
The training function shuffles training samples once at the start of each
epoch, retains a smaller final batch when needed, and performs a forward pass,
loss calculation, backward pass, and SGD update for each batch. It records
sample-weighted average training loss, validation loss, and validation
accuracy for every completed epoch.

```python
from src.neural_network import NeuralNetwork
from src.preprocessing import prepare_datasets
from src.train import train_model

datasets = prepare_datasets("data/mnist", seed=42)
network = NeuralNetwork(seed=42)
history = train_model(
    network,
    datasets["X_train"], datasets["Y_train"],
    datasets["X_val"], datasets["Y_val"],
    epochs=20,
    batch_size=64,
    learning_rate=0.01,
    patience=3,
    seed=42,
)
print(history["train_loss"][-1], history["val_accuracy"][-1])
print("Best epoch:", history["best_epoch"])
```

`train_model` returns the history lists `train_loss`, `val_loss`, and
`val_accuracy`, plus `best_epoch`, `epochs_completed`, and `stopped_early`.
Early stopping uses validation loss: when it has not improved for `patience`
consecutive epochs, training stops. The network's parameters are restored to
the lowest-validation-loss epoch before returning. Pass a fixed seed to
`NeuralNetwork` for reproducible initialization and to `train_model` for
reproducible batch shuffling. The test set is not used by this training
function.

## 11. Phase 1 results (verified)

The pipeline was executed on the real dataset:

```text
Training images:   55,000
Validation images: 5,000
Test images:       10,000
Image dimensions:  28 x 28 (784 flattened features)
Pixel value range: [0.0, 1.0]
X_train shape:     (55000, 784)
Y_train shape:     (55000, 10)
First 10 labels:   [6, 5, 3, 7, 7, 7, 0, 9, 0, 5]
```

Phase 1's **43 unit tests** continue to pass as part of the full suite.

---

## 12. Phase 5: real MNIST training

The recorded run uses the 55,000-image training split and 5,000-image
validation split. Its configuration and per-epoch history are saved in
`results/training_history.csv`; plots are saved as
`results/training_loss.png` and `results/validation_accuracy.png`. The test
set is not passed to the trainer.

To reproduce the training and save the best validation-loss checkpoint:

```python
from src.model_io import save_model
from src.neural_network import NeuralNetwork
from src.preprocessing import prepare_datasets
from src.train import train_model

data = prepare_datasets("data/mnist", seed=42)
network = NeuralNetwork(seed=42)
history = train_model(
    network,
    data["X_train"], data["Y_train"],
    data["X_val"], data["Y_val"],
    epochs=20, batch_size=128, learning_rate=0.1, patience=3, seed=42,
)
save_model(network, "models/mnist_model.npz")
```

`train_model` restores its best validation-loss parameters before returning,
so the saved file contains that checkpoint.

## 13. Phase 6: model persistence and final evaluation

`save_model` stores the architecture and `W1`, `b1`, `W2`, and `b2` in a
numeric `.npz` archive. `load_model` reads it with pickle disabled and can
create a network or load into a compatible one.

```python
from src.evaluate import evaluate_model
from src.model_io import load_model
from src.preprocessing import prepare_datasets

data = prepare_datasets("data/mnist", seed=42)
network = load_model("models/mnist_model.npz")
test_metrics = evaluate_model(network, data["X_test"], data["Y_test"])
print(test_metrics["accuracy"], test_metrics["macro_f1"])
```

Run final evaluation only after model selection is complete, and do not use
test metrics to tune the network. The saved checkpoint achieved **97.61%
accuracy** on the 10,000-image test set, exceeding the project's 95% target.
`RESULTS.md` records the measured metrics and confusion matrix, and
`THEORY.md` explains the mathematics used in the implementation.
