import pandas as pd
from sklearn.preprocessing import (LabelEncoder,StandardScaler)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score,classification_report,confusion_matrix)
from sklearn.ensemble import RandomForestClassifier

df=pd.read_csv("smart_learning_path_recommender_dataset.csv")
print(df["Readiness_Level"].value_counts(normalize=True)*100)

le=LabelEncoder()
df["Readiness_Level"]=le.fit_transform(df["Readiness_Level"])

corr=df.corr()
corr["Readiness_Level"].sort_values(ascending=False)

X=df.drop("Readiness_Level",axis=1)
y=df["Readiness_Level"]
#train_test_split
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)
#Scaling
scaler=StandardScaler()
X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)

#train
lr=LogisticRegression(max_iter=1000)
lr.fit(X_train_scaled,y_train)
y_pred=lr.predict(X_test_scaled)
#accuracy
print("Accuracy:",accuracy_score(y_test,y_pred))
print(classification_report(y_test,y_pred))
print(confusion_matrix(y_test,y_pred))
#Random Forest
rf=RandomForestClassifier(n_estimators=300,max_depth=10,min_samples_split=5,random_state=42)
rf.fit(X_train,y_train)
rf_pred=rf.predict(X_test)


print("Accuracy:",accuracy_score(y_test,rf_pred))
print(classification_report(y_test,rf_pred))

importance=pd.DataFrame({"Feature":X.columns,"Importance":rf.feature_importances_})
importance=importance.sort_values(by="Importance",ascending=False)
print(importance)

# ==============================
# Skill Gap Analyzer
# ==============================

feature_importance = {
    "Projects_Completed": 0.151,
    "DeepLearning_Score": 0.096,
    "ML_Score": 0.093,
    "LeetCode_Problems": 0.088,
    "Internship_Months": 0.082,
    "Communication_Score": 0.080,
    "Certifications": 0.078,
    "Python_Score": 0.074,
    "Statistics_Score": 0.072,
    "SQL_Score": 0.066,
    "Hackathons": 0.061,
    "GitHub_Repos": 0.059
}

WEAK_THRESHOLD = 60


def get_severity(score):
    """
    Returns severity level based on score.
    """

    if isinstance(score, (int, float)):

        if score < 40:
            return "Critical"

        elif score < 60:
            return "Moderate"

        else:
            return "Good"

    return "Needs Improvement"


def skill_gap_analyzer(user_data):

    weak_skills = []

    for feature, score in user_data.items():

        # For score-based features
        if isinstance(score, (int, float)):

            if score < WEAK_THRESHOLD:

                weak_skills.append({
                    "Skill": feature,
                    "Current_Score": score,
                    "Severity": get_severity(score),
                    "Importance": feature_importance.get(feature, 0)
                })

    weak_skills.sort(
        key=lambda x: x["Importance"],
        reverse=True
    )

    return weak_skills


def display_skill_gaps(gaps):

    print("\n========== SKILL GAP REPORT ==========\n")

    if len(gaps) == 0:

        print("No major skill gaps found.")
        return

    for idx, gap in enumerate(gaps, start=1):

        print(
            f"{idx}. {gap['Skill']}"
        )

        print(
            f"   Current Score : {gap['Current_Score']}"
        )

        print(
            f"   Severity      : {gap['Severity']}"
        )

        print(
            f"   Importance    : {gap['Importance']:.3f}"
        )

        print()


# ======================================
# Example User Input
# ======================================

user = {
    "Python_Score": 85,
    "SQL_Score": 35,
    "Statistics_Score": 45,
    "ML_Score": 75,
    "DeepLearning_Score": 30,
    "Projects_Completed": 2,
    "GitHub_Repos": 8,
    "LeetCode_Problems": 100,
    "Certifications": 1,
    "Hackathons": 0,
    "Internship_Months": 0,
    "Communication_Score": 70
}



learning_paths = {

    "Python_Score": [
        "Complete Python Fundamentals",
        "Practice OOP",
        "Solve 50 Python Problems",
        "Build Python Mini Projects"
    ],

    "SQL_Score": [
        "Learn SELECT Queries",
        "Master JOINs",
        "Learn GROUP BY",
        "Learn Window Functions",
        "Build SQL Projects"
    ],

    "Statistics_Score": [
        "Learn Probability",
        "Learn Distributions",
        "Learn Hypothesis Testing",
        "Practice Statistical Problems"
    ],

    "ML_Score": [
        "Master Scikit-Learn",
        "Learn Model Evaluation",
        "Learn Feature Engineering",
        "Build Classification Projects"
    ],

    "DeepLearning_Score": [
        "Learn Neural Networks",
        "Learn Backpropagation",
        "Learn PyTorch",
        "Build CNN Project"
    ],

    "Projects_Completed": [
        "Build 3 ML Projects",
        "Upload Projects to GitHub",
        "Create Portfolio Website"
    ],

    "GitHub_Repos": [
        "Learn Git",
        "Push Projects to GitHub",
        "Maintain Project Documentation"
    ],

    "LeetCode_Problems": [
        "Solve Easy Problems",
        "Practice Arrays and Strings",
        "Practice Trees and Graphs"
    ],

    "Certifications": [
        "Complete ML Certification",
        "Complete AI Certification"
    ],

    "Hackathons": [
        "Participate in Hackathons",
        "Build Team Projects"
    ],

    "Internship_Months": [
        "Apply for Internships",
        "Contribute to Open Source"
    ],

    "Communication_Score": [
        "Practice Presentations",
        "Improve Technical Communication",
        "Mock Interviews"
    ]
}
def generate_learning_path(gaps):

    recommendations = {}

    for gap in gaps:

        skill = gap["Skill"]

        if skill in learning_paths:

            recommendations[skill] = learning_paths[skill]

    return recommendations
def display_learning_path(recommendations):

    print("\n========== LEARNING PATH ==========\n")

    for skill, steps in recommendations.items():

        print(f"\n{skill}")

        for i, step in enumerate(steps, start=1):

            print(f"   {i}. {step}")
gaps = skill_gap_analyzer(user)

display_skill_gaps(gaps)

recommendations = generate_learning_path(gaps)

display_learning_path(recommendations)

# ======================================
# Project Recommendation Engine
# ======================================

project_recommendations = {

    "Beginner": [
        "House Price Prediction",
        "Student Performance Prediction",
        "Loan Approval Prediction",
        "Movie Recommendation System",
        "Customer Churn Prediction"
    ],

    "Intermediate": [
        "Fraud Detection System",
        "Customer Segmentation",
        "Smart Learning Path Recommender",
        "Sales Forecasting System",
        "Placement Prediction System"
    ],

    "Job Ready": [
        "RAG Chatbot",
        "Resume Screening System",
        "AI Interview Assistant",
        "Medical Diagnosis Assistant",
        "Multi-Agent Research Assistant"
    ]
}

# Convert user dictionary to DataFrame
user_df = pd.DataFrame([user])

user_df = user_df[X.columns]

# Predict readiness level
prediction = rf.predict(user_df)[0]

label_map = {
    0: "Beginner",
    1: "Intermediate",
    2: "Job Ready"
}

predicted_level = label_map[prediction]

print("\n========== READINESS PREDICTION ==========\n")
print("Predicted Level:", predicted_level)

# ======================================
# Display Projects
# ======================================

def display_projects(level):

    print("\n========== PROJECT RECOMMENDATIONS ==========\n")

    projects = project_recommendations[level]

    for idx, project in enumerate(projects, start=1):

        print(f"{idx}. {project}")

display_projects(predicted_level)

# ======================================
# Career Recommendation Engine
# ======================================

career_paths = {

    "Beginner": [
        "Data Analyst",
        "Python Developer"
    ],

    "Intermediate": [
        "Machine Learning Engineer",
        "Junior AI Engineer"
    ],

    "Job Ready": [
        "AI Engineer",
        "ML Engineer",
        "MLOps Engineer"
    ]
}

def display_careers(level):

    print("\n========== CAREER RECOMMENDATIONS ==========\n")

    careers = career_paths[level]

    for idx, career in enumerate(careers, start=1):

        print(f"{idx}. {career}")

display_careers(predicted_level)
import joblib

joblib.dump(rf, "model.pkl")
joblib.dump(le, "label_encoder.pkl")

print("Model Saved Successfully!")