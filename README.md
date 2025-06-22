# COMP6721 CNN-sational

## Venue Classification using different models
In this project, we analyze supervised and semi-supervised learning approaches for image classification. The task is to categorize multiple venue images into one of these three categories: Museum, Library, and Shopping Mall. The objective is to evaluate the performance of supervised and semi-supervised learning techniques using conventional machine learning models. We implement a comparison of Random Forests, Support Vector Machines (SVM), a semi-supervised Decision Tree using pseudo-labeling and supervised CNN Models. In the second phase of the project, to better capture image features and improve classification accuracy we improve on previous research by utilizing a supervised CNN model constructed with PyTorch.

## High-Level Description

This project addresses a multi-class image classification problem with a collection of labelled images categorized into three venue types: Museum, Library, and Shopping Mall. The objective is to correctly categorize the images by comparing and implementing supervised and semi-supervised learning approaches. We use Random Forest and SVM, two supervised learning models, to learn and evaluate results from the labeled data. We analyze a semi-supervised model using an iterative Decision Tree classifier where the model iteratively adds high-confidence predictions from the unlabeled set to its training data. Additionally, we implement a supervised Convolutional Neural Network (CNN) using PyTorch to explore deep learning-based classification. All the models are trained and assessed in both RGB and Grayscale pictures, in order to compare the model's performances. We experimented with the number of convolutional layers, training epochs, and activation functions in order to do hyperparameter tuning and increase model accuracy. 
The entire process includes image preprocessing, data splitting, exploratory data analysis (EDA), model training, validation, and comparative performance assessment using metrics like accuracy, F1-score, and confusion matrix.


## Requirements to Run the Code

This project is developed in Python and uses several key libraries for data preprocessing, model training, and visualization. The required libraries include:
- os
- numpy
- pandas
- scikit-learn
- matplotlib
- Pillow
- seaborn
- joblib
- torch
- torchvision


You can install these packages using pip. For example:
```
pip install numpy pandas
pip install scikit-learn matplotlib Pillow seaborn
```

The code is designed to run smoothly on cloud-based platforms such as Google Colab and Kaggle, which often come pre-installed with most of these libraries, making setup straightforward and accessible. To execute the CNN-based model, GPU support is recommended (but not required).

## Instruction on How to Train / Validate Your Model

We developed separate .ipynb notebooks for the SVM + Random Forest, semi-supervised Decision Tree and CNN algorithms in order to train and evaluate the models. Joblib is used to save the trained Scikit-learn models, while the CNN model is saved using torch.save().

While using Google Colab, you will have to upload the data in Google Drive, then mount the drive and update the dataset path in the notebook appropriately. For Kaggle, make sure that the dataset is uploaded to your working directory. Every notebook has its own preprocessing and model training parts and is self-contained.

Once the dataset path has been configured properly, execute all the cells in the python notebook for each model. Performance measures including accuracy, precision, recall, F1-score, and confusion matrix will be shown for comparison once each model has been validated using a predetermined validation set.

## Instructions on How to Run the Pre-Trained Model on the Provided Sample Test Dataset

The Scikit-learn trained models are saved using joblib.dump(), which can be reused without retraining. You can use joblib.load() to load the stored models and execute predictions on the test dataset. And the CNN model is restored with torch.load() and placed in evaluation mode. 

Verify that the test dataset is in the correct preprocessing format and is loaded into the DataLoader. This eliminates the need to repeat the training process and enables quick deployment and testing.

Upon execution, the notebooks will produce validation accuracy, precision, recall, F1-score and confusion matrix to visualize the predicted output.

## Source Code Package in Scikit-learn

Scikit-learn is used to implement these three models- SVM, Random Forest, and semi-supervised Decision Tree and PyTorch is used to implement the CNN model. No external frameworks are used by any of the models. The source code is divided into four major Python notebooks, each addressing a distinct modeling method or input format:
- [Random_SVM_RGB.ipynb](https://github.com/mdearif/COMP6721-CNNSational/blob/main/FirstPhase/Random_SVM_RGB.ipynb): Uses RGB picture data to construct both SVM and Random Forest classifiers.
- [Random_SVM_GreyScale.ipynb](https://github.com/mdearif/COMP6721-CNNSational/blob/main/FirstPhase/Random_SVM_GreyScale.ipynb): Similar to the previous file, but modified for grayscale image data.
- [DT_Semisupervised.ipynb](https://github.com/mdearif/COMP6721-CNNSational/blob/main/FirstPhase/DT_Semisupervised.ipynb): This file includes the iterative Decision Tree implementation for semi-supervised learning.
- [RGB_CNN.ipynb](https://github.com/mdearif/COMP6721-CNNSational/blob/main/SecondPhase/RGB_CNN.ipynb): Implements the CNN model using PyTorch on RGB images.
- [GrayScale_CNN.ipynb](https://github.com/mdearif/COMP6721-CNNSational/blob/main/SecondPhase/GrayScale_CNN.ipynb): Similar to the previous file, but modified for grayscale image data.

All these files include steps for loading and preprocessing data, training the models and evaluating model performance.

## Dataset used
- The dataset utilized in this project contains 15,000 images separated into three venue groups.
- Download link for the [**Dataset**](http://places.csail.mit.edu/browser.html)

After downloading the images, they must be arranged under a main dataset directory in distinct subfolders called museum-indoor/, library-indoor/, and shopping_mall-indoor/

### Authors
- Vaibhav Sharma
- Mohammad Ehtesham Arif
- Honey Sharma
