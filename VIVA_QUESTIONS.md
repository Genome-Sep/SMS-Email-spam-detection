# Viva / Interview Questions and Simple Answers

## Basic project questions

**1. What is the title of your project?**  
SMS and Email Spam Detection using Machine Learning.

**2. What is the aim of this project?**  
To identify whether a text message is spam or legitimate (not spam).

**3. What is spam?**  
Spam is an unwanted message, often sent for advertising, fraud, fake prizes or suspicious links.

**4. What is ham?**  
Ham means a normal, genuine message that is not spam.

**5. Why did you choose this project?**  
Because spam messages are common, and machine learning can help automatically classify text messages.

**6. What is Machine Learning?**  
Machine Learning is a part of AI in which computers learn patterns from data and use those patterns to make predictions.

**7. Which type of machine learning is used?**  
Supervised learning, because the training messages already have labels: spam or not spam.

**8. What is classification?**  
Classification means assigning an input to a category, such as spam or not spam.

## Dataset and preprocessing

**9. Which dataset did you use?**  
The UCI SMS Spam Collection for SMS messages, plus a small labelled email example file for demonstrating email text input.

**10. How many SMS records are in the UCI dataset?**  
The UCI SMS Spam Collection contains 5,574 labelled messages.

**11. What is data preprocessing?**  
It means preparing raw data before training, such as removing empty rows, handling labels and converting text into a usable form.

**12. Why do we convert text into numbers?**  
Machine-learning algorithms work with numerical values, so text must be represented as numbers.

**13. What is TF-IDF?**  
TF-IDF stands for Term Frequency–Inverse Document Frequency. It represents words numerically based on how important they are in a document compared with the full collection.

**14. What is a stop word?**  
A very common word such as “the”, “is” or “and” that may provide little useful information for this task.

**15. What is an n-gram?**  
A sequence of one or more words. Unigram means one word; bigram means two consecutive words.

## Algorithm

**16. Which algorithm did you use?**  
Multinomial Naive Bayes.

**17. Why Naive Bayes?**  
It is simple, fast and commonly used for text classification. It works well with word-count or TF-IDF features.

**18. What does Naive mean in Naive Bayes?**  
It makes a simplifying assumption that features are conditionally independent given the class.

**19. What is Bayes' theorem?**  
It calculates the probability of a hypothesis using prior probability and the likelihood of observed evidence.

**20. What is a model?**  
A trained mathematical system that has learned patterns from the training data.

## Training and evaluation

**21. What is train-test split?**  
It divides data into training data, used to learn, and testing data, used to evaluate performance on unseen examples.

**22. Why did you use 80:20?**  
It is a common simple split: 80% for training and 20% for testing. It gives the model most of the data while keeping a separate test set.

**23. What is accuracy?**  
The percentage of all predictions that are correct.

**24. What is precision?**  
Out of all messages predicted as spam, how many were actually spam.

**25. What is recall?**  
Out of all actual spam messages, how many the model correctly detected.

**26. What is F1-score?**  
The harmonic mean of precision and recall. It balances both measures.

**27. What is a confusion matrix?**  
A table showing correct and incorrect predictions for each class.

**28. Why is accuracy alone not enough?**  
If one class is much larger than the other, a model may get high accuracy while missing many spam messages. Precision and recall give more detail.

## App and future scope

**29. What is Streamlit?**  
A Python framework used to create simple interactive web apps, especially for data science and machine learning.

**30. What is Joblib used for?**  
It saves and loads the trained machine-learning model.

**31. What happens when a user enters a message?**  
The saved pipeline converts it using TF-IDF and the Naive Bayes model predicts its class.

**32. Does the app read a user's inbox automatically?**  
No. This project only classifies text pasted by the user. It does not connect to Gmail or access private messages.

**33. What are the limitations?**  
The email examples are small, the model may not understand every language or new scam style, and predictions can be wrong.

**34. How can you improve the project?**  
Use a larger labelled email dataset, add multilingual data, compare algorithms, tune parameters and test on fresh real-world data.

**35. What is the real-world use?**  
It can be a basic component of messaging or email systems to flag suspicious text for review.

## One-minute explanation
“My project is SMS and Email Spam Detection using Machine Learning. The goal is to classify a message as spam or not spam. I use labelled text data. First, I clean and prepare the data. Then TF-IDF converts words into numerical features. Multinomial Naive Bayes learns patterns from the training data. I evaluate it using a separate test set and metrics such as accuracy, precision, recall and F1-score. Finally, I use Streamlit to create a simple interface where a user can paste an SMS or email and get a prediction. This is an educational prototype and does not access anyone's inbox.”
