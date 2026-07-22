# Convolutional Neural Network Image Classifier

A convolutional neural network for CIFAR-10 image classification, implemented **entirely in NumPy**: the convolution, forward pass, full backward pass, and optimizer, and training loop are all written by hand, using no deep-learning framework in the training path. PyTorch is used only to verify that the analytically derived gradients are correct. Built as a deep learning course project.

The best configuration reaches **~66.5% test accuracy** on the full CIFAR-10 test set.

## Features

- **Convolution from scratch** via im2col: images are unfolded into patch matrices and the convolution is computed as a batched matrix multiply with `np.einsum`, the same trick real frameworks use under the hood. A naive nested-loop version is also implemented and cross-checked against the vectorized one.
- **Backpropagation derived by hand** for every parameter: the convolutional filters, both fully-connected layers, and their biases — no autograd in the training loop.
- **Gradient checking** against PyTorch autograd (max relative error), confirming the derivation is correct before training.
- **Cyclical learning rate** with warm restarts, including a "doubling" schedule where each cycle is twice as long as the last.
- **L2 regularization** and **label smoothing**.
- **Training diagnostics**: cost, loss, and accuracy tracked for train and validation sets and plotted over update steps.

## Bonus features (`Assignment3 Bonus.py`)

- **Larger network**: more filters and hidden units.
- **Horizontal-flip data augmentation.**
- **Peak learning-rate decay** across cycles.

## Architecture

```
Input: 32×32×3 image
  → Convolution   (4×4×3 filters, non-overlapping stride-4 patches)  → ReLU
  → Flatten
  → Fully connected (hidden layer)                                   → ReLU
  → Fully connected (10 units)                                       → Softmax
```

## Results

Several architectures were compared by filter size (`f`) and number of filters (`nf`), trading off accuracy against training time:

![Accuracy and training time across architectures](Bars.png)

Scaling up capacity and training length, the best model reaches **~66.5%** test accuracy on the full CIFAR-10 dataset (49,000 train / 1,000 validation / 10,000 test). Label smoothing gave a small additional gain (66.1% → 66.5%).

## Project structure

| File | Role |
|------|------|
| `Assignment3.py` | Main CNN: data loading, im2col convolution, forward/backward pass, training loop |
| `Assignment3 Bonus.py` | Extended version: larger network, flip augmentation, LR decay |
| `torch_gradient_computations.py` | PyTorch reference gradients used for gradient checking |
| `debug_info.npz` | Saved reference values for the forward/backward unit tests |
| `Bars.png` | Accuracy vs. training-time comparison across architectures |
| `Datasets/` | CIFAR-10 batch files (not included, see below) |

## Requirements

- Python 3
- [NumPy](https://numpy.org/)
- [Matplotlib](https://matplotlib.org/): training plots
- [PyTorch](https://pytorch.org/): only for gradient checking, not for training

```bash
pip install numpy matplotlib torch
```

## Dataset

Uses the CIFAR-10 Python (pickled) batches from <https://www.cs.toronto.edu/~kriz/cifar.html>. Download and extract so the batch files sit in a `Datasets/` folder next to the code:

```
Datasets/
  data_batch_1 ... data_batch_5
  test_batch
```

## Usage

Train the network and report test accuracy:

```bash
python Assignment3.py
```

Run the extended version (larger network + flip augmentation):

```bash
python "Assignment3 Bonus.py"
```

## How the convolution works

Each image is cut into non-overlapping 4×4×3 patches, and every patch is flattened into a row, producing a patch matrix of shape `(n_patches, patch_size, n_images)`. Convolution then reduces to multiplying this patch matrix by the flattened filter bank. One `einsum` call computes the response of every filter at every location for the whole batch. The backward pass mirrors this, flowing gradients back through the same contraction to update the filters. This is the im2col strategy used by production frameworks, implemented here from scratch so the mechanics are fully visible.
