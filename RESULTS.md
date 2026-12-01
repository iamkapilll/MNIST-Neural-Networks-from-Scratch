# MNIST Project Results

## Model and training setup

- **Architecture:** 784 inputs → 128 ReLU hidden neurons → 10 Softmax outputs
- **Training split:** 55,000 images
- **Validation split:** 5,000 images
- **Training configuration:** 20 maximum epochs, batch size 128, learning rate 0.1, patience 3
- **Reproducibility:** seed 42 for the train/validation split, network initialization, and mini-batch shuffling
- **Training time:** 18.54 seconds for the Phase 6 reproduction, measured around the training loop
- **Completed epochs:** 20
- **Early stopping:** No
- **Best validation checkpoint:** epoch 20
- **Best validation loss:** 0.090373
- **Best validation accuracy:** 97.46%

The Phase 5 run reported 14.18 seconds for the same configuration; this reproduction matched its best validation loss and accuracy. Elapsed wall time varied between runs. Dataset preparation, checkpoint writing, and final evaluation are excluded from the 18.54-second training time.

## Final held-out test evaluation

After training, selecting the best checkpoint by validation loss, saving it, and verifying its predictions after loading, the saved model was evaluated once on all 10,000 test images. No test examples were used for training, checkpoint selection, or tuning.

- **Test accuracy:** 97.61% (9,761 correct out of 10,000)
- **Macro precision:** 97.6073%
- **Macro recall:** 97.5896%
- **Macro F1-score:** 97.5961%

### Confusion matrix

Rows are true digits and columns are predicted digits. Entry `(i, j)` counts images whose true digit was `i` and predicted digit was `j`.

```text
true/pred     0    1    2    3    4    5    6    7    8    9
     0       968    0    0    1    0    3    1    2    3    2
     1         0 1121    3    1    0    2    2    0    6    0
     2         4    1 1003    1    1    0    5    7   10    0
     3         0    0    3  996    0    2    0    2    4    3
     4         2    0    2    0  958    0    5    3    1   11
     5         2    1    0   10    1  862    6    1    5    4
     6         5    3    2    1    6    2  938    0    1    0
     7         0    4    9    4    1    1    0  994    2   13
     8         4    0    5    6    4    2    3    3  945    2
     9         3    4    1    9    7    1    1    6    1  976
```

### Per-class metrics

Scores are percentages. Macro averages are the unweighted mean across the ten digits. A zero denominator is assigned a score of zero.

| Digit | Precision | Recall | F1-score |
| ---: | ---: | ---: | ---: |
| 0 | 97.9757% | 98.7755% | 98.3740% |
| 1 | 98.8536% | 98.7665% | 98.8100% |
| 2 | 97.5681% | 97.1899% | 97.3786% |
| 3 | 96.7930% | 98.6139% | 97.6949% |
| 4 | 97.9550% | 97.5560% | 97.7551% |
| 5 | 98.5143% | 96.6368% | 97.5665% |
| 6 | 97.6067% | 97.9123% | 97.7592% |
| 7 | 97.6424% | 96.6926% | 97.1652% |
| 8 | 96.6258% | 97.0226% | 96.8238% |
| 9 | 96.5381% | 96.7294% | 96.6337% |
| **Macro average** | **97.6073%** | **97.5896%** | **97.5961%** |

## Observations and conclusion

Training and validation loss decreased over the 20 epochs. Validation accuracy first reached 95% at epoch 5 and peaked at 97.46% in epoch 20. On the untouched test set, accuracy was 97.61%, so the assignment's 95% test-accuracy target was achieved. The strongest confusions in the matrix include 7 predicted as 9 (13 cases), 4 predicted as 9 (11), and 2 predicted as 8 (10).

The saved model is `models/mnist_model.npz`. It stores numeric weights, biases, architecture sizes, and a format version in a pickle-free NumPy archive. Prediction probabilities were exactly equal before and after saving/loading on a 512-image validation batch.

## Output files

- Best model: `models/mnist_model.npz`
- Epoch history: `results/training_history.csv`
- Training and validation loss plot: `results/training_loss.png`
- Validation accuracy plot: `results/validation_accuracy.png`
