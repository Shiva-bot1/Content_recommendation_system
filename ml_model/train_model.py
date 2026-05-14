import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def train():
    # Load processed data
    resources = pd.read_csv('dataset/processed_resources.csv')
    
    if resources.empty:
        print("Error: No resource data found.")
        return

    # 1. Initialize TF-IDF Vectorizer
    tfidf = TfidfVectorizer(stop_words='english')
    
    # 2. Create the Resource Profile Matrix
    # This turns tags like "Algebra, Math" into numerical vectors
    tfidf_matrix = tfidf.fit_transform(resources['tags'])
    
    # 3. Compute Cosine Similarity (How similar each resource is to every other)
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

    # 4. Save the "Brain"
    model_artifacts = {
        'tfidf_vectorizer': tfidf,
        'tfidf_matrix': tfidf_matrix,
        'cosine_sim': cosine_sim,
        'resource_data': resources
    }
    
    joblib.dump(model_artifacts, 'models/recommender.pkl')
    print("Step 2 Complete: Model trained and saved in 'models/recommender.pkl'.")

if __name__ == "__main__":
    train()