# Neural Networks from Scratch: MNIST Theory

This project implements a small handwritten-digit classifier using NumPy. It makes the calculations explicit: the model performs matrix multiplication and activation functions, measures its prediction error, calculates gradients, and updates its own parameters.

## 1. MNIST and the task

MNIST contains grayscale pictures of handwritten digits from 0 through 9. Each picture is 28 pixels wide and 28 pixels tall, so it has 784 pixel values. MNIST is popular because it is small enough to experiment with and familiar enough that classification results are easy to understand.

The loader reads the original compressed IDX files. Preprocessing flattens each image into 784 values, scales pixel intensities from 0–255 into 0–1, and converts each label into a ten-value one-hot row. The training pool is split reproducibly into 55,000 training images and 5,000 validation images. The separate 10,000-image test set stays unused until final evaluation.

## 2. Neurons, layers, weights, and biases

A neuron combines its inputs using weights and a bias. For an input vector (x), it first calculates

`z = w x + b`

where each weight says how strongly one input matters and the bias shifts the result. In a layer of neurons this becomes matrix multiplication: `Z = XW + b`. The bias is added to every sample row.

This network has 784 input features, 128 hidden neurons, and 10 output neurons. Its forward pass is

`Z1 = X @ W1 + b1;  A1 = ReLU(Z1)`
`Z2 = A1 @ W2 + b2; A2 = Softmax(Z2)`

For a batch of (N) images, the main shapes are `X: (N, 784)`, `W1: (784, 128)`, `W2: (128, 10)`, and `A2: (N, 10)`. Each output row contains the model's probabilities for the ten digits.

## 3. ReLU and non-linearity

ReLU is `max(0, z)): negative values become zero and positive values pass through. Without a nonlinear activation, stacking layers would still be equivalent to one linear transformation, so the model could only draw simple linear boundaries between digit classes. ReLU lets the hidden layer combine pixel patterns into more useful features. Its derivative is 1 for positive inputs and 0 at or below zero; backpropagation uses that mask.

## 4. Softmax and cross-entropy

Softmax converts the ten output scores into probabilities that sum to one. The probability for class (j) is `exp(z_j) / sum(exp(z))`. The true digit is represented by a one-hot target: nine zeros and a one at the correct class.

Categorical cross-entropy penalizes low probability on the correct class. For one sample it is `-sum(y_j * log(p_j))`; this implementation averages the sample losses in a batch. Confident correct predictions have low loss, while confident wrong predictions have high loss.

## 5. Backpropagation and the chain rule

Backpropagation applies the chain rule to work backward from the loss and determine how much each parameter contributed to the error. With softmax and categorical cross-entropy, the output-score gradient simplifies for a batch of size (m) to

`dZ2 = (A2 - Y) / m`
`dW2 = A1.T @ dZ2; db2 = sum(dZ2, axis=0)`

The hidden layer receives that error through the output weights and the ReLU derivative:

`dZ1 = (dZ2 @ W2.T) * (Z1 > 0)`
`dW1 = X.T @ dZ1; db1 = sum(dZ1, axis=0)`

These are gradients of the mean batch loss. The finite-difference test checks that the hand-derived gradients agree with small numerical changes to the parameters.

## 6. Gradient descent and learning rate

Batch gradient descent calculates each update from the whole training set. Stochastic gradient descent uses one sample per update. Mini-batch gradient descent uses a small group of samples; this project uses batches of 128. Mini-batches make more frequent updates than full-batch learning while averaging out some of the noise from single-sample updates.

SGD updates a parameter using `parameter -= learning_rate * gradient`. The learning rate controls the step size: if it is too large, updates can overshoot; if too small, learning can be slow. The project uses a learning rate of 0.1 for its recorded training run.

## 7. Generalization, overfitting, and early stopping

A model generalizes when it performs well on examples it did not train on. Overfitting happens when it learns details of the training examples that do not carry over to new data. Training loss measures fit to the training batches; validation loss and accuracy give a separate signal during model selection.

This trainer checks validation metrics after each epoch. Early stopping ends training when validation loss has failed to improve for the configured patience and restores the parameters from the best validation-loss epoch. The test set is reserved for the final, one-time evaluation, so it does not influence training or checkpoint selection.

## 8. Weight initialization

If every weight started at zero, neurons in the same layer would receive identical gradients and remain identical; they would fail to learn different features. Random initial weights break that symmetry. Biases can safely start at zero.

The hidden layer uses He initialization, with variance (2 / 	ext{fan-in}), because it pairs well with ReLU. The output layer uses Xavier (Glorot) initialization, with variance (2 / (	ext{fan-in} + 	ext{fan-out})), to keep signal scales reasonable across the layer.

## 9. Accuracy, precision, recall, F1, and confusion matrix

Accuracy is the fraction of all predictions that are correct. A confusion matrix counts outcomes by true class in its rows and predicted class in its columns. Its diagonal contains correct predictions; off-diagonal cells show which digits were confused.

For each class, precision is `TP / (TP + FP)`: among predictions of that digit, how many were right? Recall is `TP / (TP + FN)`: among true examples of that digit, how many were found? F1 is the harmonic mean `2 * precision * recall / (precision + recall)`. Macro averages take the unweighted mean of a score across classes, giving each digit equal influence. When a denominator is zero, this implementation returns zero for that score.

## 10. Numerical stability

Exponentials can overflow when Softmax receives large scores. The implementation subtracts the largest score in each row before exponentiating. This does not change the resulting probabilities, but keeps the exponentials in a safer numeric range.

Cross-entropy uses logarithms, and `log(0)` is undefined. The loss implementation clips probabilities to a small positive floor (and below one) before taking logs. Together, these safeguards keep common floating-point edge cases from producing infinite or undefined values.
