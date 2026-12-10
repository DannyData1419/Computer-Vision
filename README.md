### CM4126 Computer Vision: Medical Image Classification of Blood Cell Microscope Images

### Overview

This repository contains the coursework submission for CM4126 Computer Vision, RGU. The project investigates 8-class microscopic peripheral blood cell classification using a Cellpose-masked 150×150×3 dataset, progressing from a custom Baseline CNN to regularised Transfer Learning architectures (VGG16 and InceptionV3) with Grad-CAM visuals.

### Quick Start for reprodicibility

The notebook is designed to run end-to-end on the Google Colab Free Tier (T4 GPU) with zero manual data setup:

Open the notebook directly in Google Colab:

https://colab.research.google.com/github/DannyData1419/Computer-Vision/blob/main/CM4126 Medical Image Classification of Blood Cell Microscope Images 4.ipynb

Ensure the runtime is set to GPU (Runtime > Change runtime type > T4 GPU).

Click Runtime > Run all.

The preprocessed dataset (150×150×3 tight-cropped, Cellpose-masked) is automatically downloaded via gdown and split 70/10/20 (Train / Validation / Test).

Images remain in uint8 (0–255) in System RAM and are normalised on-the-fly per mini-batch on the GPU to stay safely within Colab's 12 GB RAM limit.

Global random seeds are fixed for reproducibility.

### Methodology Summary

Research & Data Exploration: Critical review of Mondal et al. (2025) alongside exploratory analysis of the 8-class peripheral blood cell dataset (Acevedo et al., 2020a, 2020b), addressing class imbalance with computed class weights.

Baseline Model: Custom 4-block CNN (Conv2D → BatchNormalization → MaxPooling2D) with GlobalAveragePooling2D, Dropout, Adam (lr=1e-3), and batch_size=32 (Masters & Luschi, 2018).

Solution Improvement: Transfer learning and partial fine-tuning with VGG16 and InceptionV3, incorporating microscopy-safe data augmentation, L2 regularisation, EarlyStopping, and ReduceLROnPlateau.

Evaluation & Explainability: Evaluated via Accuracy, Macro Precision/Recall/F1-Score, Confusion Matrices, ROC/AUC curves, Class-Wise Grad-CAM heatmaps, and Predicted vs. Actual error analysis.

### References

Acevedo, A., Merino, A., Alférez, S., Molina, Á., Boldú, L., & Rodellar, J. (2020a). A dataset for microscopic peripheral blood cell images for development of automatic recognition systems (Version 1) [Data set]. Mendeley Data. https://doi.org/10.17632/snkd93bnjr.1

Acevedo, A., Merino, A., Alférez, S., Molina, Á., Boldú, L., & Rodellar, J. (2020b). A dataset of microscopic peripheral blood cell images for development of automatic recognition systems. Data in Brief, 30, Article 105474. https://doi.org/10.1016/j.dib.2020.105474

Masters, D., & Luschi, C. (2018). Revisiting small batch training for deep neural networks. arXiv preprint arXiv:1804.07612. https://doi.org/10.48550/arXiv.1804.07612

Mondal, S. K., Talukder, M. S. H., Aljaidi, M., Sulaiman, R. B., Tushar, M. M. S., & Alsuwaylimi, A. A. (2025). Efficient blood cell classification from microscopic smear images using U-Net segmentation and a lightweight CNN. Scientific Reports, 15(1), Article 45693. https://doi.org/10.1038/s41598-025-26947-5

Daniel Carlier
