# LeNet-5 MNIST Digit Recognizer

A reproduction of the LeNet-5 network from the paper [Gradient-Based Learning Applied to Document Recognition](http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf) (LeCun et al.), built with PyTorch and trained on MNIST handwritten digits.

This project is meant to reproduce the architecture for understanding purposes. The network stays close to the original, but the training procedure was changed.

## Download

[**Download Testing.zip**](https://github.com/Tyler-Williams123/LeNet-5-MNIST-digit-recognizer/releases/latest/download/testing.zip) (64-bit Windows). No Python needed.

1. Extract the **whole** zip. The exe needs the files in the folder next to it.
2. Run the exe inside.
3. It tests the trained model on the 10,000 MNIST test images and prints the accuracy.
4. Press Enter to close the window.

## Results

| Dataset | Accuracy |
| --- | --- |
| Testing | 98.65% |
| Training | 98.79% |

## Network

The network follows the original architecture, with an input of 32x32 images (MNIST digits padded by 2 pixels on each side).

| Layer | Details |
| --- | --- |
| C1 | Convolution, 1 to 6 channels, 5x5 |
| S2 | 2x2 average pooling, with a learnable weight and bias for each channel |
| C3 | Convolution, 6 to 16 channels, 5x5, **partially connected** (see below) |
| S4 | 2x2 average pooling, with a learnable weight and bias for each channel |
| C5 | Convolution, 16 to 120 channels, 5x5 |
| F6 | Fully connected, 120 to 84 |
| Output | 10 radial basis function units, one per digit |

The activation function is tanh.

### Partial connectivity in C3

In the paper, each of the 16 feature maps in C3 is connected to only some of the 6 maps from S2. This reproduces that with a connectivity mask that zeroes out the weights of the missing connections.

### Radial basis function output

The output layer measures the squared distance from the F6 output to a learned center for each digit. The class scores are `exp(-beta * distance)`, and the highest score is the predicted digit.

## Training Settings

- Optimizer: Adam
- Loss: mean squared error, with one-hot labels
- Dataset: MNIST
- Epochs: 10
- Batch size: 240

## Running from Source

### Requirements

- Python 3
- PyTorch
- torchvision
- A CUDA GPU (only for training; `training.py` is set to use one)

```bash
git clone https://github.com/Tyler-Williams123/LeNet-5-MNIST-digit-recognizer.git
cd LeNet-5-MNIST-digit-recognizer
pip install torch torchvision
```

### Prepare the Data

```bash
python preprocessing.py
python test_preprocessing.py
```

- `preprocessing.py` downloads MNIST and creates the training data, `MNIST_Preprocessed.pt`. Rename it to `MNIST_Preprocessed(MSE).pt` and move it into the `data/` folder, since that is where the training scripts look for it.
- `test_preprocessing.py` creates the test data, `data/MNIST_Test_Preprocessed.pt`.

### Test the Model

```bash
python testing.py
```

This loads the included `LeNet5.pt` and prints the accuracy on the test set.

### Train the Model

```bash
python training.py
```

The weights are saved to `LeNet5.pt` when training finishes. **This overwrites the included model**, so back it up first if you want to keep it.

`trainingDataTest.py` measures accuracy on the training set.

## Project Structure

| File | Description |
| --- | --- |
| `ConvNet.py` | LeNet-5 network, including the C3 layer |
| `training.py` | Training loop |
| `testing.py` | Measures accuracy on the test set |
| `trainingDataTest.py` | Measures accuracy on the training set |
| `preprocessing.py` | Prepares the training data |
| `test_preprocessing.py` | Prepares the test data |
| `LeNet5.pt` | Trained model weights |
| `models/` | Earlier saved model weights |

## Notes

The processed data files and libraries are not included in the repository, to keep it small.