# MNIST Handwritten Digit Classifier — Neural Network from Scratch

A handwritten-digit classifier built with a Multi-Layer Perceptron (MLP)
implemented **entirely from scratch** in NumPy. No PyTorch, TensorFlow,
Keras, scikit-learn, JAX, autograd, or any other ML/DL framework is used.

**Current status: Phase 1 (dataset loading and preprocessing) complete.**
Training, forward propagation, backpropagation, and evaluation belong to
later phases and are intentionally not implemented yet.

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
├── models/                    # saved model parameters (later phases)
│
├── results/                   # generated figures and reports
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py         # Phase 1: download + IDX parsing
│   ├── preprocessing.py       # Phase 1: flatten, normalize, one-hot, split
│   ├── activations.py         # Phase 2+ (empty for now)
│   ├── loss.py                # Phase 2+ (empty for now)
│   ├── neural_network.py      # Phase 2+ (empty for now)
│   ├── optimizer.py           # Phase 2+ (empty for now)
│   ├── metrics.py             # Phase 2+ (empty for now)
│   ├── train.py               # Phase 2+ (empty for now)
│   └── evaluate.py            # Phase 2+ (empty for now)
│
├── tests/
│   ├── __init__.py
│   ├── helpers.py             # synthetic IDX writers for tests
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
and run in under a second. They cover:

- IDX image and label parsing (valid, wrong magic, truncated, trailing bytes);
- image/label shape and dtype;
- pixel normalization and range validation;
- flattening order;
- one-hot encoding and invalid labels;
- train/validation split sizes, disjointness, and seed reproducibility;
- cached downloads and download-failure cleanup;
- end-to-end `prepare_datasets` shapes and test-set isolation.

---

## 8. Phase 1 results (verified)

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

All **43** unit tests pass.

---

## 9. What comes next (not implemented yet)

Phase 2 and later will add:

- ReLU and softmax activations;
- cross-entropy loss;
- forward propagation and backpropagation;
- mini-batch SGD;
- training loop and evaluation metrics;
- `THEORY.md` and `RESULTS.md`.

Phase 1 deliberately stops at clean, verified input data.
