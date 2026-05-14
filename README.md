# Weakly Supervised Remote Sensing Segmentation using Partial Focal Cross-Entropy Loss

This repository contains a framework for performing semantic segmentation on aerial imagery using sparse, point-based annotations instead of dense masks. By utilizing a custom Partial Focal Cross-Entropy (pfCE) loss, the model can learn effectively from extremely limited data.

---

## 🛰️ Methodology

The system is designed to tackle the high cost of manual data labeling in remote sensing.

* **Architecture**: A Fully Convolutional Network (FCN) using a ResNet-50 backbone.
* **Transfer Learning**: The model uses pre-trained weights from ImageNet to leverage existing spatial features, ensuring stable convergence even with sparse labels.
* **pfCE Loss**: A custom loss function that calculates gradients only from labeled points while incorporating a focal mechanism to handle class imbalances.

### The Loss Function
The mathematical formulation for the partial Focal Cross-Entropy loss is:

$$pfCE = \frac{\sum (Focal\_loss(pre, GT) \cdot MASK_{labeled})}{\sum MASK_{labeled}}$$

---

## 📊 Dataset & Simulation

The framework was tested using the **Semantic Segmentation of Aerial Imagery (Dubai)** dataset.
* **Classes**: Building, Land, Road, Vegetation, Water, and Unlabelled.
* **Point Simulation**: A dataset wrapper systematically degrades dense masks by randomly sampling $N$ points per class to simulate real-world sparse tagging.

---

## 🧪 Experimental Results

Two training runs were conducted for 5 epochs using the Adam optimizer with a learning rate of $1e-4$.

| Metric | Run A ($N=1$ point/class) | Run B ($N=15$ points/class) |
| :--- | :--- | :--- |
| **Final Training Loss** | 1.0912 | 0.6773 |
| **Final mIoU** | 0.1571 (15.71%) | 0.1904 (19.04%) |

### Key Findings
* Moving from 1 point to 15 points per class resulted in an approximate **38% drop in training loss**.
* The model achieved a **15.7% mIoU** with only **one labeled pixel per class**, demonstrating the effectiveness of the pfCE loss combined with transfer learning.

---

## 💻 Requirements

* `torch`
* `torchvision`
* `numpy`
* `PIL`
* `matplotlib`