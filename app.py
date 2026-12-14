import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Course Recommender | Item-Based CF", page_icon="🎓", layout="wide")

@st.cache_resource
def load_artifacts():
    return joblib.load("item_cf_deploy.pkl")

data = load_artifacts()
user_item_matrix = data['user_item_matrix']
item_sim_df = data['item_sim_df']
course_catalog = data['course_catalog']

def get_item_cf_recommendations(user_ratings_series, top_n=5):
    taken = user_ratings_series[user_ratings_series > 0]
    if taken.empty:
        fallback = course_catalog.sort_values('avg_rating', ascending=False).head(top_n).copy()
        fallback['predicted_score'] = fallback['avg_rating'].round(3)
        return fallback

    sim_subset = item_sim_df[taken.index]
    scores = sim_subset.dot(taken) / (sim_subset.sum(axis=1) + 1e-9)
    unseen_scores = scores[user_ratings_series == 0].nlargest(top_n)

    recs = pd.DataFrame({
        'course_name': unseen_scores.index,
        'predicted_score': unseen_scores.values.round(4)
    }).merge(course_catalog, on='course_name', how='left')
    return recs

st.title("🎓 Online Course Recommendation System")
st.subheader("Model: Item-Based Collaborative Filtering (Cosine Similarity)")
st.markdown("Recommends courses based on item-to-item learner rating patterns across **43,242 users** and **100,000 interactions**.")

st.sidebar.header("Recommendation Settings")
mode = st.sidebar.radio("Select Mode:", ["Existing Learner (by User ID)", "Interactive Demo (Pick Courses)"])
top_n = st.sidebar.slider("Number of Recommendations (Top-N):", min_value=3, max_value=10, value=5)

if mode == "Existing Learner (by User ID)":
    active_users = user_item_matrix.gt(0).sum(axis=1).sort_values(ascending=False).index.tolist()
    selected_user = st.selectbox("Select or search a Learner User ID:", active_users[:500])

    user_row = user_item_matrix.loc[selected_user]
    taken_courses = user_row[user_row > 0]

    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown(f"### 📚 Courses Completed by User `{selected_user}`")
        history_df = pd.DataFrame({
            'Course Name': taken_courses.index,
            'User Rating': taken_courses.values.round(2)
        })
        st.dataframe(history_df, width='stretch', hide_index=True)

    with col2:
        st.markdown(f"### ✨ Top {top_n} Recommended Courses")
        recs_df = get_item_cf_recommendations(user_row, top_n=top_n)
        st.dataframe(
            recs_df[['course_name', 'instructor', 'difficulty_level', 'avg_rating', 'course_price', 'predicted_score']],
            width='stretch',
            hide_index=True
        )
else:
    st.markdown("### 🛠️ Pick 1 to 3 Courses You Enjoyed")
    selected_courses = st.multiselect(
        "Choose completed courses:",
        options=sorted(item_sim_df.columns.tolist()),
        default=["Python for Beginners"]
    )
    if selected_courses:
        custom_ratings = pd.Series(0.0, index=item_sim_df.columns)
        for c in selected_courses:
            custom_ratings[c] = 5.0

        recs_df = get_item_cf_recommendations(custom_ratings, top_n=top_n)
        st.markdown(f"### ✨ Top {top_n} Recommended Next Courses")
        st.dataframe(
            recs_df[['course_name', 'instructor', 'difficulty_level', 'avg_rating', 'course_price', 'predicted_score']],
            width='stretch',
            hide_index=True
        )
    else:
        st.info("Select at least one course above to generate Item-Based CF recommendations.")
