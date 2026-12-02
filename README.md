# Visualising Feature Learning in Convolutional Neural Networks

A small convolutional network is trained separately on MNIST and CIFAR-10, then the first two convolutional layers are plotted so you can see how image complexity changes the features the model learns.

Notebook by Olasupo Abimbola (module: Machine Learning and Neural Network).

## Goal

Compare internal feature maps across layers, using one architecture on a simple grayscale dataset and a more complex colour dataset. The network is deliberately small so the maps stay readable. Accuracy is recorded only as a check that the model learned something useful from each dataset.

## Data and model

MNIST and CIFAR-10 are downloaded at runtime with `tensorflow.keras.datasets`. Neither dataset is stored in this repository. Pixel values are scaled from 0-255 to 0-1. MNIST is reshaped to add a channel axis. CIFAR-10 already has three channels.

| | MNIST | CIFAR-10 |
| --- | --- | --- |
| What it contains | Grayscale handwritten digits, classes 0-9 | Colour photographs: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck |
| Shapes printed in the notebook | Train `(60000, 28, 28)`, test `(10000, 28, 28)`, then `(N, 28, 28, 1)` after reshape | Train `(50000, 32, 32, 3)`, test `(10000, 32, 32, 3)` |
| Model input | `(28, 28, 1)` | `(32, 32, 3)` |

The same `cnn_function` builds both models:

1. Conv2D, 16 filters, 3 x 3, ReLU
2. MaxPooling2D, 2 x 2
3. Conv2D, 32 filters, 3 x 3, ReLU
4. MaxPooling2D, 2 x 2
5. Flatten
6. Dense, 64 units, ReLU
7. Dense, 10 units, softmax

Both runs use Adam, sparse categorical crossentropy, accuracy, 10 epochs, batch size 64, and `validation_split=0.1`. In the saved notebook the MNIST model has 56,714 parameters and the CIFAR-10 model has 79,530. The counts differ because the input shapes differ.

## Visualisation

- Sample images are drawn with Matplotlib. MNIST uses a grayscale colourmap. CIFAR-10 is shown in colour, including five training images in one figure.
- After training, a second Keras model returns the outputs of the first and second `Conv2D` layers (layer indexes 0 and 2).
- One test image from each dataset is passed through that model. The saved MNIST image is labelled 7. The saved CIFAR-10 image is labelled cat.
- The first 16 channels of each layer are drawn in a 4 by 4 grid with the viridis colourmap and saved as PNG files.

| | MNIST | CIFAR-10 |
| --- | --- | --- |
| Training examples | ![MNIST training example, a digit 6](images/mnist_example.png) | ![CIFAR-10 training examples: frog, truck, truck, deer, automobile](images/cifar_example.png) |
| Test image used for the maps | ![Original MNIST test image, label 7](images/original_test_mnist.png) | ![Original CIFAR-10 test image, label cat](images/original_test_cifar.png) |
| First convolutional layer | ![MNIST first convolutional layer, 16 feature maps](images/mnist_layer1.png) | ![CIFAR-10 first convolutional layer, 16 feature maps](images/cifar_layer1.png) |
| Second convolutional layer | ![MNIST second convolutional layer, 16 feature maps](images/mnist_layer2.png) | ![CIFAR-10 second convolutional layer, 16 feature maps](images/cifar_layer2.png) |

## Key findings

These figures are the values already stored in the executed notebook. The notebook does not set a random seed, so training again will not reproduce them exactly.

- MNIST test accuracy is 0.9882 and test loss is 0.0399. CIFAR-10 test accuracy is 0.6635 and test loss is 0.9728. The schedule and architecture family are the same for both.
- On the saved MNIST maps, the first convolutional layer responds to edges and strokes of the digit. The second layer is more abstract and combines those parts into digit-level structure.
- On the saved CIFAR-10 maps, the activations are harder to read. Even the first layer does not look like simple object parts. The notebook links this to colour, texture, background, and the wider variation in natural images.
- Printed feature-map shapes are `(1, 26, 26, 16)` and `(1, 11, 11, 32)` for MNIST, and `(1, 30, 30, 16)` and `(1, 13, 13, 32)` for CIFAR-10.

## Repository structure

```
.
├── LICENSE
├── README.md
├── requirement.txt
├── Notebook(Code)/
│   └── Visualising_Feature_Learning_in_Convolutional_Neural_Networks.ipynb
├── images/
│   ├── cifar_example.png
│   ├── cifar_layer1.png
│   ├── cifar_layer2.png
│   ├── mnist_example.png
│   ├── mnist_layer1.png
│   ├── mnist_layer2.png
│   ├── original_test_cifar.png
│   └── original_test_mnist.png
├── references/
│   └── resources.md
└── tutorial/
    └── Visualising Feature Learning in Convolutional Neural Networks.pdf
```

- `Notebook(Code)/Visualising_Feature_Learning_in_Convolutional_Neural_Networks.ipynb` is the analysis, with outputs saved from the run described above.
- `images/` holds the figures that notebook wrote.
- `tutorial/Visualising Feature Learning in Convolutional Neural Networks.pdf` is the written tutorial.
- `references/resources.md` lists papers, dataset pages, and background links.
- `requirement.txt` lists the Python packages. The filename is `requirement.txt`, not `requirements.txt`.

## How to run

You need Python 3, pip, and an internet connection on the first run so Keras can download MNIST and CIFAR-10.

### 1. Clone the repository

```bash
git clone https://github.com/ao25aaf/Visualizing-Feature-Learning-in-CNNs.git
cd Visualizing-Feature-Learning-in-CNNs
```

### 2. Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirement.txt
```

On Windows, activate the environment with `.venv\Scripts\activate` instead of `source .venv/bin/activate`.

`requirement.txt` installs `tensorflow`, `numpy`, `matplotlib`, `notebook`, and `jupyter`. Versions are not pinned, so pip installs the current releases of those packages.

### 3. Start Jupyter on the notebook

From the repository root:

```bash
python -m jupyter notebook "Notebook(Code)/Visualising_Feature_Learning_in_Convolutional_Neural_Networks.ipynb"
```

### 4. Which cells to run

Run the cells from the top through the CIFAR-10 feature-map plots.

Skip the last code cell unless you are inside Google Colab. That cell imports `google.colab`, zips the `images` folder, and calls `files.download`. Outside Colab it stops with `ModuleNotFoundError: No module named 'google'`. Every cell before it is local Python.

The notebook saves PNGs to `images/` relative to the kernel working directory. Jupyter uses the folder that contains the notebook, so a local run writes `Notebook(Code)/images/`. The figures already committed under `images/` at the repository root come from a run whose working directory was the project root, which is how the original Colab session behaved. After a local run you can copy the new files into that folder:

```bash
mkdir -p images
mv "Notebook(Code)/images/"*.png images/
```

### 5. Run in Google Colab instead

Upload the notebook, or open the GitHub repository `ao25aaf/Visualizing-Feature-Learning-in-CNNs` in Colab. Colab already provides the libraries named in `requirement.txt`. Run every cell, including the last one. That cell downloads `cnn_images.zip`.

### What a successful run prints

- MNIST shapes `(60000, 28, 28)` and then `(60000, 28, 28, 1)`, and CIFAR-10 shape `(50000, 32, 32, 3)`.
- A Keras model summary, then 10 training epochs for each dataset.
- Test loss and test accuracy for each dataset.
- Feature-map shapes for both convolutional layers, and the PNG files listed above.

The slow step is `model.fit` for 10 epochs. The log in the notebook shows 844 steps per MNIST epoch (54,000 training images after the 10% validation split) and 704 steps per CIFAR-10 epoch (45,000 training images).

## References

Citations and links are in the notebook and in [`references/resources.md`](references/resources.md). The two dataset sources are:

- LeCun, Y., Bottou, L., Bengio, Y., and Haffner, P. (1998). *Gradient-Based Learning Applied to Document Recognition*. Proceedings of the IEEE. http://yann.lecun.com/exdb/mnist/
- Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. University of Toronto. https://www.cs.toronto.edu/~kriz/cifar.html

## Licence

MIT. See [LICENSE](LICENSE).
