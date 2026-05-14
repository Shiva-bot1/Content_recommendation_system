import pandas as pd
import joblib
from sklearn.metrics.pairwise import cosine_similarity

def get_recommendations(student_id, num_recommendations=3):
    # Load the trained model and student gaps
    try:
        model = joblib.load('models/recommender.pkl')
        gaps = pd.read_csv('dataset/student_gaps.csv')
        resources = model['resource_data']
    except Exception as e:
        return f"Error loading model: {e}"

    # 1. Find the topics this student struggles with
    student_weaknesses = gaps[gaps['student_id'] == student_id]['topic'].tolist()

    # 2. Cold Start Logic: If no weaknesses, recommend top/default resources
    if not student_weaknesses:
        return resources.head(num_recommendations)[['title', 'type', 'tags']]

    # 3. Determine the student's difficulty level from their lowest score
    student_gaps_data = gaps[gaps['student_id'] == student_id]
    lowest_score = student_gaps_data['score'].min()

    if lowest_score < 40:
        target_difficulty = "Beginner"
    elif lowest_score < 60:
        target_difficulty = "Intermediate"
    else:
        target_difficulty = "Advanced"

    filtered_resources = resources[resources['difficulty'] == target_difficulty]
    if filtered_resources.empty:
        filtered_resources = resources

    # 4. Convert student weakness into the same vector space as the resources
    # We join the weak topics into a single string for comparison
    query_text = " ".join(student_weaknesses)
    query_vec = model['tfidf_vectorizer'].transform([query_text.lower()])

    # 5. Calculate Similarity between the student's gap and filtered resources
    filtered_indices = filtered_resources.index.tolist()
    filtered_tfidf_matrix = model['tfidf_matrix'][filtered_indices]
    similarity_scores = cosine_similarity(query_vec, filtered_tfidf_matrix).flatten()

    # 6. Get top N indices from the filtered subset
    top_indices = similarity_scores.argsort()[-num_recommendations:][::-1]

    return filtered_resources.iloc[top_indices][['title', 'type', 'tags']]

if __name__ == "__main__":
    # Test the system for Student 101
    print("\n--- Generating Recommendations for Student 101 ---")
    recommendations = get_recommendations(student_id=101)
    print(recommendations)