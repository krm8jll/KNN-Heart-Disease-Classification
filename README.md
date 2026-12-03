# KNN Heart Disease Classification

Machine Learning Lab Task on K Nearest Neighbors.

Name: Karamat Jalal
Registration No: BSAI-25S-0158
BS Artificial Intelligence, 4th Semester, Shifa Tameer-e-Millat University

## About

In this lab I used the KNN algorithm to predict whether a patient has heart disease or not. I used the Heart Disease UCI dataset from Kaggle. It has 303 patients, 13 input features and a target column (1 means heart disease, 0 means no heart disease).

## Files

- `knn_heart_disease.ipynb` : notebook with code, outputs and answers to the conceptual questions
- `knn_heart_disease.py` : same code as a Python file
- `data/heart.csv` : dataset
- `images/accuracy_vs_k.png` : accuracy graph for different K values

## What I did

1. Loaded the dataset using Pandas
2. Checked the first five rows, shape, features, target and missing values
3. Removed duplicate rows and fixed wrong values in ca and thal
4. Split the data into 70% training and 30% testing
5. Scaled the features using StandardScaler
6. Trained KNeighborsClassifier and made predictions
7. Calculated accuracy for K = 3, 5, 7 and 9

## Results

| K | Accuracy |
|---|---|
| 3 | 76.92% |
| 5 | 79.12% |
| 7 | 81.32% |
| 9 | 83.52% |

K = 9 gave the best accuracy (83.52%).

![Accuracy graph](images/accuracy_vs_k.png)

## How to run

```
pip install -r requirements.txt
python knn_heart_disease.py
```
