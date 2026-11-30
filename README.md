🛍️ Product Review Sentiment Analyzer

⚫ About the Project

The Product Review Sentiment Analyzer is a Machine Learning and Natural Language Processing (NLP) based project.

This project helps users understand customer opinions about products by analyzing their reviews.

It automatically classifies customer reviews into three categories:

- 😊 Positive
- 😞 Negative
- 😐 Neutral

Instead of reading hundreds of customer reviews manually, users can upload a CSV file or enter a single review to get the sentiment result.

The project uses Machine Learning to analyze text and provides an easy-to-use web application built with Streamlit.


⚫ Project Objectives

- To understand customer opinions through product reviews.
- To clean and prepare review data for analysis.
- To use NLP techniques to process customer review text.
- To train a Machine Learning model for sentiment classification.
- To classify reviews into Positive, Negative and Neutral categories.
- To display the results using charts and visualizations.
- To provide a simple and interactive web application.


⚫ Technologies Used

Technology| Purpose
Python| Main programming language
Pandas| Data cleaning and handling
NumPy| Numerical operations
NLP| Processing customer review text
Scikit-learn| Machine Learning and TF-IDF
Joblib| Saving and loading the trained model
Matplotlib| Creating charts
Seaborn| Data visualization
Streamlit| Building the web application
Git & GitHub| Version control and team collaboration


⚫ Project Methodology

Our project follows these steps:

1. Data Collection: Collected product review data for sentiment analysis.
2. Data Preprocessing: Removed missing values, duplicate records and unwanted data.
3. Text Preprocessing: Cleaned review text and prepared it for NLP processing.
4. Feature Extraction: Converted text into numerical features using TF-IDF.
5. Model Training: Trained Machine Learning models using the prepared dataset.
6. Model Evaluation: Checked model performance using accuracy, precision, recall and F1-score.
7. Prediction: Used the trained model to predict the sentiment of new reviews.
8. Deployment: Connected the model to a Streamlit web application.



⚫ Main Features

1. Single Review Analysis

Users can enter an individual product review and get its predicted sentiment.

2. Sentiment Classification

The system identifies whether a review is Positive, Negative or Neutral.

3. Batch Review Analysis

Users can upload a CSV file containing multiple product reviews for sentiment analysis.

4. Sentiment Visualization

The application displays charts showing the distribution of positive, negative and neutral reviews.

5. Word Cloud

Displays frequently used words from customer reviews to help understand common opinions.

6. Interactive Dashboard

Provides a simple interface where users can enter reviews, upload files and view results.


⚫ Project Structure

Product-Review-Sentiment-Analyzer/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── model/
│   ├── train_model.py
│   ├── predict.py
│   ├── sentiment_pipeline.joblib
│   └── model_metadata.json
│
├── streamlit/
│   ├── app.py
│   ├── predict.py
│   ├── Product_sentiment_analysis/
│   ├── tests/
│   ├── .streamlit/
│   └── requirements.txt
│
├── reports/
│   └── model_evaluation.txt
│
├── requirements.txt
├── README.md
└── .gitignore


⚫ Model Evaluation

The Machine Learning model is evaluated using the following measures:

- Accuracy: Shows how many predictions are correct.
- Precision: Measures how many predicted reviews belong to the correct sentiment category.
- Recall: Measures how many actual reviews of a category are correctly identified.
- F1-Score: Gives a balance between precision and recall.
- Confusion Matrix: Shows correct and incorrect predictions for each sentiment category.

Actual model scores are available in the model evaluation report.


👥 Team Members

This project is developed by a team of three members.

Member| Responsibility
T.Joshna| Data Collection and Preprocessing
M.Jyoshna| Machine Learning Model Training
G.Sai pavan| Streamlit UI Development and Integration

⚫ Future Improvements

- Improve model accuracy using advanced NLP techniques.
- Support multiple languages.
- Add more product review datasets.
- Improve the detection of sarcasm and complex opinions.
- Connect the application with e-commerce platforms.
- Add more charts and detailed review analysis.


⚫ Conclusion

The Product Review Sentiment Analyzer helps users understand customer opinions in a simple and effective way.

By using NLP and Machine Learning, the system can automatically classify product reviews into different sentiment categories.

The Streamlit application makes it easy to enter reviews, upload datasets and view analysis results.

This project shows how Machine Learning can be used to solve real-world problems and make customer feedback analysis easier.


⚫ License

This project is developed for educational purposes as part of an academic project.
