# RealWaste Image Classifier

An image classifier that sorts photos of waste into 9 material classes. I compare a small CNN trained from scratch with a pretrained ResNet18 fine-tuned on the same data, then wrap the best model in a Gradio demo.

## Results

| Model | Test accuracy | Macro F1 |
|---|---|---|
| Baseline CNN (from scratch) | 67.5% | 0.673 |
| ResNet18 (fine-tuned) | **89.8%** | **0.904** |

Both models are evaluated on the same 713 test images that were never used for training or model selection. For reference, the original RealWaste paper reports a best accuracy of 89.19% (with a different split, so it is not a direct comparison).

## Dataset

[RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste) from the UCI Machine Learning Repository: 4,752 colour photos of real waste collected at a landfill, in 9 classes.

| Class | Images |
|---|---|
| Cardboard | 461 |
| Food Organics | 411 |
| Glass | 420 |
| Metal | 790 |
| Miscellaneous Trash | 495 |
| Paper | 500 |
| Plastic | 921 |
| Textile Trash | 318 |
| Vegetation | 436 |

![Images per class](images/class_counts.png)

The classes are not balanced (Plastic has almost 3 times as many images as Textile Trash). That is why I report macro F1 next to accuracy. Macro F1 gives every class the same weight, so a model cannot score well just by doing well on the large classes.

![Sample images](images/samples.png)

## Method

### Data preparation

- **Split:** stratified 70 / 15 / 15 into train (3,326), validation (713) and test (713) with seed 42. Stratified means every class keeps the same proportion in all three sets.
- **Preprocessing:** every image is resized to 224x224 and normalized with the ImageNet mean and standard deviation for each colour channel. ResNet18 was pretrained on images normalized this way, and the CNN uses the same input so the comparison is fair.
- **Augmentation (training set only):** random horizontal flip and random rotation up to 15 degrees. This shows the model slightly different versions of each photo so it overfits less. Validation and test images are not augmented, so they measure the model on fixed images.

### Model 1: Baseline CNN

A small network trained from scratch:

- 3 blocks of Conv (3x3), ReLU and MaxPool, with 16, 32 and 64 filters. Each MaxPool halves the image size (224 to 112 to 56 to 28).
- One linear layer from the flattened features to the 9 classes.
- About 475,000 trainable parameters.
- Adam optimizer, learning rate 1e-3, cross-entropy loss, 10 epochs.

### Model 2: ResNet18 with transfer learning

ResNet18 pretrained on ImageNet, with its final layer replaced by a new layer with 9 outputs. Training has two phases:

1. **Frozen backbone (3 epochs, lr 1e-3):** only the new final layer is trained (4,617 parameters). The new layer starts random, so training it alone first stops its large early errors from damaging the pretrained weights.
2. **Full fine-tuning (5 epochs, lr 1e-4):** all 11.2 million parameters are unfrozen and trained with a smaller learning rate, so the whole network adapts gently to waste photos.

For both models, the weights with the best validation accuracy are saved and used for testing.

## Training

Trained locally on an NVIDIA RTX 4050 Laptop GPU (6 GB) with batch size 32.

![Baseline CNN training curves](images/cnn_curves.png)

The CNN reaches 69.3% best validation accuracy. Training accuracy (77%) pulls ahead of validation, so it is starting to overfit.

![ResNet18 training curves](images/resnet_curves.png)

ResNet18 reaches 72.1% validation accuracy with only the final layer trained, which already beats the CNN. After unfreezing (dashed line), validation accuracy jumps to 84% in one epoch and ends at 90.3%.

## Evaluation

![ResNet18 confusion matrix](images/confusion_matrix.png)

Per-class results for ResNet18 on the test set:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Cardboard | 0.984 | 0.913 | 0.947 |
| Food Organics | 0.897 | 0.984 | 0.938 |
| Glass | 0.814 | 0.905 | 0.857 |
| Metal | 0.849 | 0.907 | 0.877 |
| Miscellaneous Trash | 0.836 | 0.747 | 0.789 |
| Paper | 0.973 | 0.960 | 0.966 |
| Plastic | 0.874 | 0.855 | 0.864 |
| Textile Trash | 0.933 | 0.875 | 0.903 |
| Vegetation | 1.000 | 0.985 | 0.992 |

ResNet18 got 73 of the 713 test images wrong. Some examples:

![Wrong predictions](images/wrong_predictions.png)

## Key findings

- **Transfer learning made the biggest difference.** ResNet18 beat the CNN by about 22 points of accuracy and raised macro F1 from 0.67 to 0.90. With only 3,326 training images, the CNN had to learn edges and textures from scratch. ResNet18 reused features learned from more than a million ImageNet photos and only had to adapt them.
- **Freezing first, then unfreezing, worked well.** The frozen phase gave a good starting point, and the full fine-tuning phase added another 18 points of validation accuracy.
- **Shiny materials get confused.** The most common mistakes were Plastic predicted as Glass (9) or Metal (9), and Metal predicted as Plastic (7). Bottles, cans and containers look alike when they are reflective, crushed or dirty.
- **Miscellaneous Trash is the hardest class** (recall 0.747). It is a catch-all class with no single look, so its errors spread across Plastic, Metal, Food Organics and Textile Trash.
- **Natural materials are the easiest.** Vegetation, Food Organics and Paper all have recall above 0.95 because their colours and textures are distinctive.

## Demo

`app.py` is a Gradio app that runs locally. Upload a photo of a waste item, or click one of the example photos, and it shows the top 3 predicted classes with their probabilities using the fine-tuned ResNet18.

```bash
python app.py
```

Then open http://127.0.0.1:7860 in your browser.

## How to run

```bash
git clone https://github.com/Tanvir-h-simon/waste-image-classifier.git
cd waste-image-classifier
python -m venv .venv
.venv\Scripts\activate          # Windows (on macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

For GPU training, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/).

1. Download RealWaste from the [UCI page](https://archive.ics.uci.edu/dataset/908/realwaste) and unzip it into `data/`. The notebook finds the class folders automatically.
2. Open `notebooks/notebook.ipynb` and run all cells. It trains both models, saves the weights to `models/` and the plots to `images/`.
3. Run `python app.py` to start the demo. The trained ResNet18 weights are already in `models/`, so you can run the demo without training.

## Project structure

```
waste-image-classifier/
├── notebooks/
│   └── notebook.ipynb    # data, training and evaluation
├── app.py                # Gradio demo
├── examples/             # sample photos for the demo
├── images/               # plots used in this README
├── models/               # trained weights (baseline_cnn.pth, resnet18_best.pth)
├── requirements.txt
└── data/                 # RealWaste images (not in git)
```

## Tools

Python, PyTorch, torchvision, scikit-learn, pandas, matplotlib, Gradio.
