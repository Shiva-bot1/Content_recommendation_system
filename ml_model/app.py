from fastapi import FastAPI, HTTPException
from recommendation_engine import get_recommendations

app = FastAPI(title="Edu-Recommend API", version="1.0")

@app.get("/")
def home():
    return {"message": "Welcome to the Recommendation Engine API"}

@app.get("/recommend/{student_id}")
def recommend(student_id: int):
    try:
        # Call your existing AI logic
        results_df = get_recommendations(student_id, num_recommendations=3)
        
        # Convert the Pandas DataFrame into a standard JSON format
        if isinstance(results_df, str): # Catch errors returned as strings
            raise HTTPException(status_code=500, detail=results_df)
            
        return {
            "student_id": student_id,
            "recommendations": results_df.to_dict(orient="records")
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# To run this, use the terminal command below