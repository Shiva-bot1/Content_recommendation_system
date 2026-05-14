import pandas as pd
import os

def preprocess():
    # Ensure directories exist
    if not os.path.exists('models'): os.makedirs('models')
    
    # Load data
    try:
        students = pd.read_csv('dataset/students.csv')
        resources = pd.read_csv('dataset/learning_resources.csv')
        scores = pd.read_csv('dataset/quiz_scores.csv')
    except FileNotFoundError as e:
        print(f"Error: {e}. Ensure CSV files are in the 'dataset/' folder.")
        return

    # 1. Clean Resource Tags (lowercase and remove punctuation)
    resources['tags'] = resources['tags'].str.lower().str.replace(',', ' ')
    
    # 2. Identify Performance Gaps
    # Calculate average score per student per topic
    avg_scores = scores.groupby(['student_id', 'topic'])['score'].mean().reset_index()
    
    # Define "Gaps" as any topic with an average score < 60
    gaps = avg_scores[avg_scores['score'] < 60]
    
    # 3. Save processed data for the next step
    resources.to_csv('dataset/processed_resources.csv', index=False)
    gaps.to_csv('dataset/student_gaps.csv', index=False)
    
    print("Step 1 Complete: Data preprocessed and 'student_gaps.csv' created.")

if __name__ == "__main__":
    preprocess()