# SMS & Email Spam Detection System

A beginner-friendly BCA (AI) machine-learning project that classifies a text message as **Spam** or **Not Spam (Ham)**. It includes a Streamlit web app, a training script, a Jupyter notebook, and viva preparation.

## 1. What this project does
- Accepts SMS or email text from the user.
- Converts text into numerical features using **TF-IDF**.
- Predicts Spam / Not Spam using **Multinomial Naive Bayes**.
- Shows a confidence/probability bar in the Streamlit app.
- Trains and evaluates the model with a train/test split.

> Academic note: The included starter email examples are small demonstration data, not a large representative email corpus. The main public benchmark used here is the UCI SMS Spam Collection. For a stronger email-specific evaluation, add a properly labelled public email corpus and retrain. This project is a learning prototype, not a production email security filter.

## 2. Project structure
```text
SMS_Email_Spam_Detection_BCA/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── VIVA_QUESTIONS.md
├── PRESENTATION_SCRIPT.md
├── data/
│   └── email_samples.csv
├── models/                 # model files are created after training
└── notebooks/
    └── Spam_Detection.ipynb
```

## 3. Setup (Windows)
Open Command Prompt / Terminal inside this project folder.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt, or run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## 4. Train the model
```bash
python train_model.py
```
The script downloads the official UCI SMS Spam Collection through `ucimlrepo` (internet required), combines it with the small email demonstration CSV, trains the model, prints evaluation metrics, and saves files in `models/`.

## 5. Run the web application
```bash
streamlit run app.py
```
A browser tab should open. Choose SMS or Email, paste text, and click **Check Message**.

## 6. Run the Jupyter notebook
```bash
jupyter notebook
```
Open `notebooks/Spam_Detection.ipynb` and run cells from top to bottom. The notebook downloads the SMS dataset using `ucimlrepo`.

## 7. GitHub upload
1. Sign in at https://github.com/ and click **New repository**.
2. Repository name: `sms-email-spam-detection-bca`.
3. Set it to **Public** (or Private if your college requires).
4. Do not add a README or .gitignore on GitHub because these are already in this folder.
5. Open terminal in this project folder and run:

```bash
git init
git add .
git commit -m "Initial commit - SMS and Email Spam Detection"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/sms-email-spam-detection-bca.git
git push -u origin main
```
Replace `YOUR-USERNAME` with your GitHub username. If Git asks you to sign in, complete the browser sign-in prompt. Never share your password or token.

### Upload without commands
You can also create the repository on GitHub, open it, choose **Add file → Upload files**, drag the project files/folders into the page, and click **Commit changes**. The command-line method is better for future updates.

## 8. Common problems
- `ModuleNotFoundError`: activate `.venv` and run `pip install -r requirements.txt`.
- `ucimlrepo` download error: check internet, then retry `python train_model.py`.
- `Model not found`: run `python train_model.py` before starting Streamlit.
- `streamlit is not recognized`: use `python -m streamlit run app.py`.
- Wrong folder: terminal path should end with `SMS_Email_Spam_Detection_BCA`.

## 9. Dataset and attribution
SMS Spam Collection: Almeida, T. & Hidalgo, J. (2011), UCI Machine Learning Repository, DOI: https://doi.org/10.24432/C5CC84. UCI lists the dataset under CC BY 4.0. Dataset page: https://archive.ics.uci.edu/dataset/228/sms+spam+collection

Email starter examples in `data/email_samples.csv` are small hand-written teaching examples for demonstrating the same text-classification workflow. They are not a substitute for a large public email dataset.

## 10. Important concepts
- **Spam:** unwanted or fraudulent message.
- **Ham:** legitimate message.
- **TF-IDF:** gives higher importance to useful words and lower importance to very common words.
- **Naive Bayes:** a probability-based classification algorithm using Bayes' theorem and a simplifying independence assumption.
- **Train/test split:** keeps some data aside to test the model on examples it did not train on.
- **Accuracy:** fraction of all predictions that are correct. Also inspect precision, recall and F1-score, especially when spam is less common.
