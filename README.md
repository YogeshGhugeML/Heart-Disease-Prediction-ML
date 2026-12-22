# ❤️ Heart Disease Prediction Using Machine Learning

An end-to-end Machine Learning project that analyzes patient health parameters and predicts the possibility of heart disease. The project includes Exploratory Data Analysis, data preprocessing, model training, performance evaluation, and an interactive Streamlit web application.

## 📌 Project Overview

Heart disease is one of the major health concerns worldwide. This project explores how machine learning classification algorithms can identify patterns in patient health data and generate predictions.

A user-friendly web application called **HeartCare** was developed using Streamlit, allowing users to enter health parameters and receive a model-generated prediction.

## 🚀 Live Demo

**Try the HeartCare application here:**

[Click here to open HeartCare – Heart Disease Prediction](https://heartcare-ml-app.streamlit.app/)

Explore the application by entering patient health parameters and viewing the model's prediction.


## 🎯 Project Workflow

1. **Exploratory Data Analysis (EDA)**
   - Understanding the dataset and its structure.
   - Analyzing numerical and categorical features.
   - Identifying patterns, distributions, and relationships.
   - Visualizing data using charts and graphs.

2. **Data Preprocessing and Cleaning**
   - Handling missing or inconsistent data.
   - Encoding categorical variables.
   - Preparing input features for machine learning.
   - Feature scaling.

3. **Model Training**
   - Training multiple classification algorithms.
   - Comparing model performance.
   - Evaluating predictions using accuracy and F1-score.

4. **Model Evaluation**
   - Comparing different classification models.
   - Selecting models based on evaluation metrics.

5. **Web Application Development**
   - Building an interactive interface using Streamlit.
   - Accepting patient health information.
   - Displaying prediction results and model probability.
   - Generating a downloadable assessment report.

## 🤖 Machine Learning Models

The following classification algorithms were trained and evaluated:

| Model | Accuracy | F1-Score |
|---|---:|---:|
| Logistic Regression | 86.96% | 88.57% |
| K-Nearest Neighbors (KNN) | 86.41% | 88.15% |
| Naive Bayes | 85.33% | 86.83% |
| Support Vector Machine (SVM) | 84.78% | 86.79% |
| Decision Tree | 78.26% | 80.58% |

**Best-performing model:** Logistic Regression, based on the reported accuracy and F1-score.
### Why KNN?

KNN was selected for the final application as part of exploring different machine learning classification techniques. It uses a similarity-based approach to predict outcomes based on nearby data points. Although Logistic Regression achieved slightly better evaluation scores, KNN provided a good opportunity to understand distance-based classification, feature scaling, and model deployment as part of this end-to-end project.

## 🖥️ HeartCare – Web Application

The project includes an interactive Streamlit application with the following features:

- Patient information input.
- Heart health parameter collection.
- Symptoms and exercise-related information.
- Heart disease prediction results.
- Positive-class probability visualization.
- Patient summary.
- Downloadable assessment report.

### Application Screenshots

**1. Heart Health Assessment Interface**

![HeartCare Home Page](screenshots/homepage.png)

**2. Prediction Results and Assessment**

![HeartCare Prediction Results](screenshots/prediction_result.png)

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn, Plotly
- **Machine Learning:** Scikit-learn
- **Model Persistence:** Joblib
- **Web Application:** Streamlit
- **Development Environment:** Jupyter Notebook, VS Code

## 📂 Project Structure

```text
Heart-Disease-Prediction-ML/
│
├── app/
│   └── app.py
│
├── models/
│   ├── KNN_heart_d.pkl
│   ├── scaler.pkl
│   └── columns.pkl
│
├── notebooks/
│   └── HeartdiseaseFinal.ipynb
│
├── screenshots/
│   ├── homepage.png
│   └── prediction_result.png
│
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Heart-Disease-Prediction-ML.git
```

### 2. Navigate to the project directory

```bash
cd Heart-Disease-Prediction-ML
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
python -m streamlit run app/app.py
```

The application will open in your default web browser.

## 🚀 Future Improvements

- Hyperparameter tuning for improved model performance.
- Experimenting with ensemble learning algorithms.
- Improving model evaluation using precision, recall, confusion matrix, and ROC-AUC.
- Deploying the application online.
- Improving the user interface and adding more visualizations.

## 👨‍💻 Author

**Yogesh Ghuge**

GitHub: https://github.com/YogeshGhugeML

## ⚠️ Disclaimer

This project is developed for educational and learning purposes only. The predictions are generated by a machine learning model and are not a substitute for professional medical advice, diagnosis, or treatment.

The model has not been clinically validated and should not be used to make medical decisions.



