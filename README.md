# Fashion-MNIST: dense vs convolutional neural networks

Coursework for CSE5ML (Machine Learning), Master of Data Science, La Trobe University.

The notebook trains and compares 11 neural networks in TensorFlow/Keras on [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist): 28×28 greyscale images of clothing in 10 classes. Every model is scored on the same 10,000-image test set.

- **Task 1: dense networks** (no convolution): sigmoid vs ReLU, 64 vs 256 neurons, 1 vs 3 hidden layers
- **Task 2: convolutional networks**: 16 vs 64 filters, 1, 2 and 4 convolutional layers, with Dropout in the deepest model
- **Task 3: optimiser and learning rate**: the best CNN retrained with Adam, and with SGD at a 10× smaller and 10× larger learning rate

## Results

| Rank | Model | What changed | Parameters | Test accuracy |
|---:|---|---|---:|---:|
| 1 | CNN-4 + Adam (lr 0.001) | CNN-4, Adam optimiser | 467,818 | **92.81%** |
| 2 | CNN-4 | 4 conv layers (32, 32, 64, 64) + Dropout | 467,818 | 91.70% |
| 3 | CNN-2 | 1 conv layer, 64 filters | 1,386,506 | 89.87% |
| 4 | CNN-1 | 1 conv layer, 16 filters | 347,690 | 89.78% |
| 5 | CNN-3 | 2 conv layers (32, 64 filters) | 225,034 | 89.75% |
| 6 | MLP-4 | 3 hidden layers: 512-256-128 ReLU | 567,434 | 87.96% |
| 7 | MLP-3 | 1 hidden layer: 256 ReLU | 203,530 | 87.64% |
| 8 | CNN-4 + SGD (lr 0.001) | 10× smaller learning rate | 467,818 | 86.35% |
| 9 | MLP-2 | 1 hidden layer: 64 ReLU | 50,890 | 86.31% |
| 10 | MLP-1 | 1 hidden layer: 64 sigmoid | 50,890 | 85.49% |
| 11 | CNN-4 + SGD (lr 0.1) | 10× larger learning rate | 467,818 | 10.00% |

Models 2–10 use SGD (learning rate 0.01, momentum 0.9).

**Findings**

- Convolution beats depth: every CNN outperforms every dense network trained with the same optimiser, even CNN-3 with fewer than half of MLP-4's parameters.
- Optimiser settings matter as much as architecture: the same CNN-4 ranges from 92.81% with Adam to 10%, no better than guessing, when SGD's learning rate is 10× larger.
- Shirts are the hardest class: the best model recognises only 73.9% of them, while trousers, sandals and bags are all above 98%.

## Run it

```bash
pip install tensorflow scikit-learn pandas numpy matplotlib jupyter
jupyter notebook fashion_mnist_neural_networks.ipynb
```

The dataset downloads automatically through `keras.datasets.fashion_mnist`. Training all 11 models takes a while on a CPU.
