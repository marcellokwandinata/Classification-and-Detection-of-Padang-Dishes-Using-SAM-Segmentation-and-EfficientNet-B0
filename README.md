# Classification and Detection of Padang Dishes Using SAM Segmentation and EfficientNet-B0
## Members of Group 3 :
- 535250061 Lulu Lydia Andrean
- 535250088 Aurelian Alfreda
- 535250089 Marcello Kwandinata
- 535250119 Marchella Yonansyah

## Project Description

This project implements food image segmentation and classification to identify various Padang dishes using SAM (Segment Anything Model) and EfficientNet-B0.

The system combines image segmentation and deep learning classification to identify multiple dishes in a single image of Nasi Padang.

The project also compares two classification pipelines:
- Baseline: EfficientNet-B0 using original images.
- Proposed Method: FoodSAM + EfficientNet-B0 using segmented food images.

## Dataset

The dataset used in this project is obtained from Kaggle:

- Original Dataset: [Padang Food Dataset – Kaggle](https://www.kaggle.com/datasets/faldoae/padangfood)
- Download Dataset: [Google Drive – Dataset ZIP](https://drive.google.com/file/d/1-f5DqGlJ6NexvXc01t0ejuwvsX_md2b4/view?usp=sharing)

The dataset contains 993 images distributed across 9 food classes.

### Dataset Classes

No. Class, Images
1. ayam_goreng, 107 
2. ayam_pop, 113 
3. daging_rendang, 104
4. dendeng_batokok, 109
5. gulai_ikan, 111
6. gulai_tambusu, 103
7. gulai_tunjang, 119 
8. telur_balado, 111 
9. telur_dadar, 116 
Total: 993

## Project Structure

```text
UAS/
│
├── test_images/
│   ├── Nasi padang ayam pop.jpg
│   ├── Nasi padang beberapa lauk.jpg
│   ├── Nasi padang gulai ikan.jpg
│   ├── Nasi Padang Gulai Tambusu.jpg
│   ├── Nasi padang gulai tunjang.jpg
│   └── Nasi padang rendang, telur balado.jpg
│
├── archive.zip
│
└── Kelompok3_FoodSAM_EfficientNetB0_5Fold_9Kelas.ipynb
```

## Methodology

### 1. Image Segmentation – SAM / FoodSAM

SAM (Segment Anything Model) with ViT-B architecture is used to generate food region masks.

The segmentation process includes:
- Generating segmentation masks.
- Filtering masks based on area and image characteristics.
- Combining selected masks.
- Extracting food regions through cropping.
- Using original images as fallback when suitable food regions cannot be extracted.

### 2. Image Classification – EfficientNet-B0

EfficientNet-B0 is used to classify the segmented food images into 9 different classes.

The training configuration includes:
- Image size: 224 × 224 pixels.
- Batch size: 32.
- Epochs: 10.
- Optimizer: AdamW.
- Learning rate: 0.0003.
- Data augmentation for training images.

### 3. Model Evaluation

Stratified 5-Fold Cross Validation is used to evaluate model performance.

The evaluation metrics include:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

The performance of the proposed method is compared against the baseline EfficientNet-B0 model.

### 4. Multiple Food Detection

The final model is also used to detect multiple dishes in a single Nasi Padang image.

The detection process includes:
- Generating object masks using SAM.
- Extracting candidate food regions.
- Classifying each detected region using EfficientNet-B0.
- Filtering predictions based on confidence scores.
- Applying Non-Maximum Suppression (NMS) to remove overlapping detections.

The system also groups detected dishes into four categories:
- Ayam
- Ikan
- Telur
- Daging

## Installation and Requirements

The project uses Python and Jupyter Notebook.

Required libraries include:

- PyTorch
- Torchvision
- Segment Anything
- OpenCV
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Pillow
- TQDM

Install the required libraries using:

```bash
pip install segment-anything opencv-python scikit-learn pandas tqdm pillow matplotlib
```

PyTorch and Torchvision should be installed separately according to the available CUDA configuration.

## How to Run
1. Clone or download this repository.
2. Download the dataset from the Google Drive link provided above.
3. Place `archive.zip` in the same directory as the Jupyter Notebook.
4. Make sure the `test_images` folder is also in the project directory.
5. Open `Kelompok3_FoodSAM_EfficientNetB0_5Fold_9Kelas.ipynb`.
6. Install the required dependencies.
7. Run the notebook cells sequentially.

The notebook will automatically extract the dataset, perform segmentation, train the classification models, evaluate the results, and test multiple food detection using the images in `test_images`. A CUDA-compatible GPU is recommended for model training and segmentation.

### Testing with New Images
If you want to test the multiple food detection using your own images:
1. Save or copy your new images into the `test_images/` folder.
2. Re-run the **last cell** in the notebook to run inference and view the detection results on the new images (no need to retrain the model).

A CUDA-compatible GPU is recommended for model training and segmentation.

## Output

The notebook generates several outputs, including:

- Segmented food images.
- Training history and evaluation metrics.
- Confusion matrices.
- Model comparison graphs.
- Classification prediction results.
- Final trained model (`model_final_foodsam.pt`).
- Multiple food detection results.

## Technologies Used

- Python
- Jupyter Notebook
- PyTorch
- Torchvision
- Segment Anything Model (SAM)
- EfficientNet-B0
- OpenCV
- Scikit-learn
- Matplotlib

## References

- [Padang Food Dataset – Kaggle](https://www.kaggle.com/datasets/faldoae/padangfood)
- [Segment Anything Model (SAM)](https://github.com/facebookresearch/segment-anything)
- [EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks](https://arxiv.org/abs/1905.11946)
