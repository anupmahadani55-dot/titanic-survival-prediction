# Titanic Survival Prediction using Logistic Regression

Hi, this is my machine learning project based on the Titanic dataset. In this project, I tried to predict whether a passenger survived or not using Logistic Regression.

I made this project using Python in Google Colab. This project helped me understand how machine learning works with real data and how we can use that data to make predictions.

## About the dataset

The dataset contains information about 891 passengers. Some of the features I used in this project are:

- Age
- Gender
- Passenger class
- Ticket fare
- Number of siblings or spouses
- Number of parents or children
- Embarked location

## What I did in this project

First, I loaded the dataset and checked the data. After that, I checked missing values and duplicates. Then I prepared the data for model training.

I also created some graphs to understand the dataset better. After preprocessing, I trained the model using Logistic Regression and checked how well it performed on the testing data.

Finally, I saved the trained model using Joblib.

## Libraries I used

- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## My model result

After running the project, I got the following results:

- Algorithm: Logistic Regression
- Total records: 891
- Testing records: 179
- Accuracy: 79.89%
- ROC-AUC score: 0.8436

The model predicted passenger survival with around 80% accuracy on the testing data.

## Files in this repository

- `titanic_logistic.ipynb` – This notebook contains my Python code, graphs and model results.

## How to run this project

1. Download the notebook from this repository.
2. Open Google Colab.
3. Upload the notebook.
4. Run all the cells.

## What I learned

While doing this project, I learned about data cleaning, handling missing values, data visualization, model training and testing. I also learned how accuracy and other evaluation scores help us understand model performance.

There is still room to improve the model by trying different algorithms and feature engineering.

Thanks for checking out my project!
