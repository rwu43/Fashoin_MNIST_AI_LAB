
# Lab Report: Neural Network Architectures and Results

## 1. Network Architecture

In this lab, I built one shallow dense network, one deeper dense network, and one CNN network.

In each network, each neuron computes a weighted sum:

`z = w * x + b`

where:
- `x` represents the inputs.
- `w` represents the weights for each input.
- `b` is the bias that controls the activation threshold.

Then, the sum is passed to an activation function and becomes the input of the next layer to control neuron firing.

All networks share the following settings:
- Validation split = 0.1
- Learning rate = 0.1
- Total epochs = 10

### Network 1: Shallow Dense Network

Network 1 is the shallow dense network. It has only one hidden layer with 64 neurons.

Each neuron takes 784 inputs flattened from a 28 * 28 grayscale image. This allows softmax to categorize each input into 10 classes and output 10 possibilities. Each pixel is scaled from 0–255 to 0–1 so that SGD gradient descent can work.

The activation function is sigmoid:

`sigmoid(z) = 1 / (1 + e^(-z))`

Its output ranges from 0 to 1.

The output layer has one neuron for each class, which is 10 neurons in total. Softmax turns each output score into probabilities that sum to 1. The largest probability will be the predicted class.

The parameter count is:

`(784 + 1) * 64 + (64 + 1) * 10 = 50,890`

Training time: **18.1 seconds**.

### Network 2: Deeper Dense Network

Network 2 is the deeper dense neural network. I built this network in two steps. First, I added one more hidden layer with 64 neurons. Then, I increased the number of neurons in each layer from 64 to 128.

I did this to examine the impact of increasing the number of layers and neurons separately.

This network uses ReLU as the activation function:

`ReLU(z) = max(0, z)`

The first hidden layer can help detect patterns in the pixels, and the second layer combines them into higher-level features for classification.

**Step 1: Adding one more hidden layer with 64 neurons**

The parameter count is:

`(784 + 1) * 64 + (64 + 1) * 64 + (64 + 1) * 10 = 55,050`

Training time: **18.4 seconds**.

**Step 2: Increasing the number of neurons in both layers to 128**

The parameter count is:

`(784 + 1) * 128 + (128 + 1) * 128 + (128 + 1) * 10 = 118,282`

Training time: **32 seconds**.

### Network 3: Convolutional Neural Network (CNN)

Network 3 is the convolutional network. Unlike the first two networks, it keeps the 28 * 28 grid as input because it needs to know which pixels are neighbours.

It uses the processes of convolution and max pooling in the middle on the 28 * 28 * 1 grid, and then flattens the input for the final softmax output.

**Convolution process**

The convolution process uses 8 filters of 3 * 3 grids. Each grid has learned weights and one bias.

Each filter slides over the image, computes a weighted sum as mentioned above for each position, and applies ReLU. It does this to detect local patterns, such as an edge or corner. This way, it can work against location biases.

**Max pooling process**

The max pooling process uses a pool size of 2 * 2. It aims to keep the strongest value in each 2 * 2 block.

Doing so helps halve the size to 13 * 13 * 8. This has no parameters or learned weights, which reduces computation. The features are also less sensitive to small shifts of the garment.

At last, it is flattened into a 1D array:

`13 * 13 * 8 = 1,352`

This goes to the softmax output layer.

The parameter count is:

`(1,352 + 1) * 10 = 13,530`

Training time: **134.3 seconds**.

---

## 2. Analysis and Results

After 10 epochs, we can see that both training and validation accuracy for all networks are still increasing. This means there is still room to improve. Therefore, more epochs can be used in future studies to better examine the results.

There is no sign of overtraining, as validation accuracy is still increasing and remains below training accuracy.

### Network 1: Shallow Dense Network

The shallow dense network performs the worst among all three networks.

After 10 epochs:
- Training accuracy: **85.28%**
- Validation accuracy: **84.58%**
- Test accuracy: **84.03%**

### Network 2: Deeper Dense Network

The deeper dense network with ReLU performs a little better than the shallow dense network.

After adding an extra layer of 64 neurons, its validation accuracy reached **87.70%** after 10 epochs, with a test accuracy of **87.02%**.

This is about 3% better than the shallow dense network with only 4,000 extra parameters.

After increasing the number of neurons to 128 in both layers, validation accuracy reached **87.93%** after 10 epochs, with a test accuracy of **87.14%**.

Increasing the number of neurons helps very slightly, and the improvement is not as significant as adding one more layer of 64 neurons.

### Network 3: CNN Network

The CNN network's validation accuracy reached **88.67%** after 10 epochs, with a test accuracy of **88.41%**.

Both are the highest among the three networks, with the fewest parameters. Therefore, I decided to build a confusion matrix for it.

### Confusion Matrix Analysis

The confusion matrix shows that:
- 195 Shirts are misidentified as T-shirts/tops.
- 104 Pullovers are misidentified as Coats.
- 101 Shirts are identified as Coats.

These are the top three most frequently confused pairs.

This is reasonable because all of these classes have similar 2D structures, with two sleeves connecting to a centre piece.

---

## 3. Recommendation

Based on the above analysis, if time is not limited but computational resources are limited, I would recommend the CNN network because it has the highest test accuracy with the fewest parameters.

However, if time is limited but computing resources are not limited, I would recommend the network with two layers of 64 neurons. Its test accuracy is only about 1% lower than the CNN, but it is approximately 7 times faster to train.
