# Email Spam Detector

A small desktop app that classifies messages as **spam** or **ham** (normal), built with Python, scikit-learn and Tkinter.

## What it does
- Loads a labeled dataset (CSV)
- Cleans the text and converts it to TF-IDF features
- Trains either **Naive Bayes** or **Logistic Regression**
- Shows Accuracy, Precision, Recall and F1-score
- Lets you paste any message and check if it's spam

## How to run
1. Install Python 3.9+
2. Install the libraries: `pip install -r requirements.txt`
3. Download the SMS Spam Collection dataset (`spam.csv`) from Kaggle
4. Run: `python spam_detector.py`
5. Click **Load CSV**, choose the algorithm, click **Train**, then test your own messages

## Tech used
Python, scikit-learn, pandas, Tkinter

## Goal
Classify messages and reduce unwanted ones.
