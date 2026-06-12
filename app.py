
import streamlit as st
import pandas as pd
import joblib

# ==========================
# Load Model
# ==========================

model = joblib.load("model.pkl")

# ==========================
# Feature Importance
# ==========================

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

# ==========================
# Learning Paths
# ==========================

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

# ==========================
# Projects
# ==========================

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

# ==========================
# Careers
# ==========================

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

# ==========================
# Helper Functions
# ==========================

def get_severity(score):

    if score < 40:
        return "Critical"

    elif score < 60:
        return "Moderate"

    return "Good"


def skill_gap_analyzer(user):

    weak_skills = []

    for feature, score in user.items():

        if score < WEAK_THRESHOLD:

            weak_skills.append({
                "Skill": feature,
                "Score": score,
                "Severity": get_severity(score),
                "Importance": feature_importance.get(feature, 0)
            })

    weak_skills.sort(
        key=lambda x: x["Importance"],
        reverse=True
    )

    return weak_skills


# ==========================
# UI
# ==========================

st.title("🎯 Smart Learning Path Recommender")

st.write(
    "Analyze your AI Engineer readiness and get personalized recommendations."
)

python_score = st.slider("Python Score",0,100,50)
sql_score = st.slider("SQL Score",0,100,50)
statistics_score = st.slider("Statistics Score",0,100,50)
ml_score = st.slider("ML Score",0,100,50)
deep_learning_score = st.slider("Deep Learning Score",0,100,50)

projects_completed = st.slider("Projects Completed",0,10,2)
github_repos = st.slider("GitHub Repos",0,30,5)
leetcode_problems = st.slider("LeetCode Problems",0,500,50)
certifications = st.slider("Certifications",0,10,1)
hackathons = st.slider("Hackathons",0,10,0)
internship_months = st.slider("Internship Months",0,12,0)
communication_score = st.slider("Communication Score",0,100,50)

if st.button("Analyze Readiness"):

    user = {
        "Python_Score": python_score,
        "SQL_Score": sql_score,
        "Statistics_Score": statistics_score,
        "ML_Score": ml_score,
        "DeepLearning_Score": deep_learning_score,
        "Projects_Completed": projects_completed,
        "GitHub_Repos": github_repos,
        "LeetCode_Problems": leetcode_problems,
        "Certifications": certifications,
        "Hackathons": hackathons,
        "Internship_Months": internship_months,
        "Communication_Score": communication_score
    }

    user_df = pd.DataFrame([user])

    prediction = model.predict(user_df)[0]

    label_map = {
        0: "Beginner",
        1: "Intermediate",
        2: "Job Ready"
    }

    level = label_map[prediction]

    st.success(f"Predicted Level: {level}")

    gaps = skill_gap_analyzer(user)

    st.subheader("Top Skill Gaps")

    for gap in gaps[:3]:

        st.write(
            f"• {gap['Skill']} ({gap['Severity']})"
        )

    st.subheader("Learning Path")

    for gap in gaps[:3]:

        skill = gap["Skill"]

        if skill in learning_paths:

            st.markdown(f"### {skill}")

            for step in learning_paths[skill]:

                st.write(f"✅ {step}")

    st.subheader("Recommended Projects")

    for project in project_recommendations[level]:

        st.write(f"🚀 {project}")

    st.subheader("Career Recommendations")

    for career in career_paths[level]:

        st.write(f"🎯 {career}")

