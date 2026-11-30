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


⚫ Repository Branches & Project Structure

The repository is organized into `main` (which holds the complete integrated project and documentation) and three categorized branches for each stage of the workflow:

| Branch | Purpose | Included Files |
|---|---|---|
| `main` | Complete integrated codebase & documentation | All project files + `README.md` |
| `data-preprocessing` | Data exploration, cleaning, and processed dataset | `preprocessing code/analysis.ipynb`, `processed data/cleaned_reviews.csv.gz` |
| `model` | Model training, inference script, and trained artifacts | `train_model.py`, `predict.py`, `predict.cpython-315.pyc`, `sentiment_pipeline.joblib`, `model_metadata.json` |
| `streamlit-frontend` | Streamlit web application, UI config, and tests | `app.py`, `.streamlit/config.toml`, `tests/test_app.py`, `requirements.txt`, `pyrightconfig.json`, `.gitignore` |

### `main` File System

```text
Product_sentiment_analysis/
│
├── preprocessing code/                 # [Branch: data-preprocessing]
│   └── analysis.ipynb                  # Data exploration and preprocessing notebook
│
├── processed data/                     # [Branch: data-preprocessing]
│   └── cleaned_reviews.csv.gz          # Cleaned and preprocessed review dataset
│
├── train_model.py                      # [Branch: model] ML model training & evaluation script
├── predict.py                          # [Branch: model] Sentiment prediction helper module
├── predict.cpython-315.pyc             # [Branch: model] Compiled Python bytecode for predict.py
├── sentiment_pipeline.joblib           # [Branch: model] Saved TF-IDF + classifier pipeline
├── model_metadata.json                 # [Branch: model] Model metrics and configuration metadata
│
├── app.py                              # [Branch: streamlit-frontend] Streamlit web application
├── .streamlit/                         # [Branch: streamlit-frontend]
│   └── config.toml                     # Streamlit theme and server configuration
├── tests/                              # [Branch: streamlit-frontend]
│   └── test_app.py                     # Automated tests for the Streamlit app
├── requirements.txt                    # [Branch: streamlit-frontend] Python dependencies
├── pyrightconfig.json                  # [Branch: streamlit-frontend] Type-checker configuration
├── .gitignore                          # [Branch: streamlit-frontend] Git ignore rules
│
└── README.md                           # [Branch: main] Project & branch documentation
```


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
