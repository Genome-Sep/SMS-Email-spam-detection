# SMS \& Email Spam Detection System

Hello every one I'm Genome this is my BCA (AI) machine-learning project that classifies pasted SMS or email text as **Spam** or **Not Spam (Ham)**. The project includes a Streamlit interface, a model-training script, a Jupyter notebook, and viva/presentation notes.

## Project overview

Spam messages may contain unwanted promotions, fake prizes, suspicious links, or phishing attempts. This project demonstrates how supervised machine learning can learn patterns from labelled text and classify a new message.

### Main features

* Classifies pasted SMS and email text as Spam or Not Spam.
* Displays an estimated spam probability.
* Uses TF-IDF to convert text into numerical features.
* Uses Multinomial Naive Bayes for classification.
* Provides a Streamlit web interface.
* Includes a Jupyter notebook and a separate training script.

> \*\*Important:\*\* This is an educational prototype. It does not connect to Gmail or read inboxes. It only analyses text pasted by the user. Predictions are estimates and are not a guarantee that a message is safe.

## Technologies used

|Technology|Purpose|
|-|-|
|Python|Main programming language|
|Pandas|Loading and handling tabular data|
|Scikit-learn|Text vectorization, model training and evaluation|
|TF-IDF|Converts message text into numerical features|
|Multinomial Naive Bayes|Classification algorithm|
|Streamlit|Interactive web application|
|Joblib|Saving and loading the trained model|
|Jupyter Notebook|Exploring and explaining the workflow|


## Application Screenshots

### 1. Spam SMS Detection

<img src="screenshots/spam_sms.png" width="500" alt="Spam SMS Detection">

### 2. Normal SMS Detection

<img src="screenshots/normal_sms.png" width="500" alt="Normal SMS Detection">

### 3. Spam Email Detection

<img src="screenshots/spam_email.png" width="500" alt="Spam Email Detection">
```text
User pastes an SMS or email
            |
            v
       TF-IDF vectorizer
            |
            v
  Trained Multinomial Naive Bayes
            |
            v
   Spam / Not Spam prediction
            |
            v
 Estimated spam probability shown
```

## Dataset

* **SMS data:** UCI SMS Spam Collection, containing 5,574 labelled SMS messages.
* **Email examples:** `data/email\_samples.csv` contains 40 small, hand-written teaching examples to demonstrate email text input.

The email examples are not a large representative email corpus. Therefore, the reported test metrics should not be interpreted as a validated email-specific performance result.

Dataset source: [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)  
Citation: Almeida, T. A. and Hidalgo, J. M. (2011), SMS Spam Collection, UCI Machine Learning Repository. DOI: [10.24432/C5CC84](https://doi.org/10.24432/C5CC84).

## Model and evaluation

The project uses a Scikit-learn pipeline containing:

1. `TfidfVectorizer` — lowercases text, removes English stop words, and creates unigram and bigram features.
2. `MultinomialNB` — learns the relationship between text features and the two message classes.

The combined dataset is split into 80% training data and 20% test data, using `random\_state=42` and stratification.

### Recorded test results

|Metric|Result|
|-|-:|
|Accuracy|96.35%|
|Spam precision|1.00|
|Spam recall|0.72|
|Spam F1-score|0.84|

Confusion matrix (rows = actual class, columns = predicted class; order: Not Spam, Spam):

```text
                Predicted
                Not Spam  Spam
Actual Not Spam    907      0
Actual Spam         38     97
```

**Interpretation:** The model correctly classified 907 not-spam messages and 97 spam messages in the recorded test run. It missed 38 actual spam messages. Although overall accuracy is 96.35%, spam recall is 0.72, so improving the detection of missed spam messages is a useful next step.

These are the results from the recorded run. Results may vary if the dataset or training process changes.

## Project structure

```text
SMS\_Email\_Spam\_Detection\_BCA/
├── app.py
├── train\_model.py
├── train\_model\_old.py
├── requirements.txt
├── README.md
├── PRESENTATION\_SCRIPT.md
├── VIVA\_QUESTIONS.md
├── data/
│   └── email\_samples.csv
├── models/
│   └── spam\_model.joblib
└── notebooks/
    └── Spam\_Detection.ipynb
```

`train\_model\_old.py` is an earlier backup of the training script and is not required to run the current project.

## Installation and setup (Windows)

Open Command Prompt in the project folder.

### 1\. Create and activate a virtual environment

```bash
python -m venv .venv
.venv\\Scripts\\activate
```

### 2\. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 3\. Train the model

```bash
python train\_model.py
```

The training script downloads the UCI SMS dataset from the UCI repository, combines it with the email teaching examples, trains the model, prints evaluation metrics, and saves the model to `models/spam\_model.joblib`.

An internet connection is required for the first training run.

### 4\. Start the Streamlit app

```bash
python -m streamlit run app.py
```

Open the local URL shown in the terminal, usually `http://localhost:8501`.

## How to use the application

1. Choose **SMS** or **Email** from the message-type dropdown.
2. Paste the message text into the text area.
3. Click **Check Message**.
4. Read the Spam / Not Spam prediction and estimated spam probability.

## Jupyter Notebook

To explore the machine-learning workflow:

```bash
jupyter notebook
```

Open `notebooks/Spam\_Detection.ipynb` and run the cells from top to bottom. The notebook demonstrates loading data, splitting it, training the pipeline, evaluating predictions, testing a sample, and saving the model.

## Limitations and future improvements

* The email demonstration dataset is small; add a larger labelled email dataset for meaningful email-specific evaluation.
* Spam recall can be improved by comparing algorithms, tuning model parameters, and adjusting the classification threshold.
* Add multilingual SMS/email data to support more languages.
* Test the model on a separate, newer dataset to assess how well it generalises.
* Add a confusion-matrix visualisation and more detailed evaluation charts.

## Project learning outcomes

Through this project, the student practises:

* Understanding supervised machine learning and text classification.
* Preparing labelled text data.
* Applying TF-IDF vectorization.
* Training a Multinomial Naive Bayes classifier.
* Evaluating a model with accuracy, precision, recall, F1-score, and a confusion matrix.
* Building a simple ML web app with Streamlit.
* Saving a trained model with Joblib.
* Managing and publishing source code using Git and GitHub.

## Author

BCA (Artificial Intelligence) student project.

Repository: [SMS-Email-spam-detection](https://github.com/Genome-Sep/SMS-Email-spam-detection)

