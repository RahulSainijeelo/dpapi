from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
from typing import List, Optional
import logging
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Diabetes Prediction API",
    description="AI-powered diabetes risk prediction based on patient medical data",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Configure CORS for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure for your specific domain in production
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

# Global variables for model components
model = None
scaler = None
feature_names = None

@app.on_event("startup")
async def load_model():
    """Load model components on startup"""
    global model, scaler, feature_names
    
    try:
        logger.info("Loading model components...")
        
        # Load model
        model = joblib.load("diabetes_model.joblib")
        logger.info("✅ Model loaded successfully")
        
        # Load scaler
        scaler = joblib.load("scaler.joblib")
        logger.info("✅ Scaler loaded successfully")
        
        # Load feature names
        feature_names = joblib.load("feature_names.pkl")
        logger.info(f"✅ Feature names loaded: {len(feature_names)} features")
        
        logger.info("🚀 All model components loaded successfully!")
        
    except Exception as e:
        logger.error(f"❌ Error loading model: {str(e)}")
        raise RuntimeError(f"Failed to load model components: {str(e)}")

# Input data model
class DiabetesInput(BaseModel):
    gender: str  # "Male" or "Female"
    age: float   # Age in years
    hypertension: int  # 0 or 1
    heart_disease: int  # 0 or 1
    bmi: float   # Body Mass Index
    HbA1c_level: float  # HbA1c percentage
    blood_glucose_level: float  # Glucose level
    smoking_history: str  # "never", "former", "current", "not current", "ever", "No Info"

    class Config:
        schema_extra = {
            "example": {
                "gender": "Female",
                "age": 45.0,
                "hypertension": 0,
                "heart_disease": 0,
                "bmi": 25.5,
                "HbA1c_level": 6.2,
                "blood_glucose_level": 140.0,
                "smoking_history": "never"
            }
        }

# Output data model
class DiabetesPrediction(BaseModel):
    prediction: int
    probability: float
    risk_level: str
    risk_percentage: str
    message: str
    confidence: str

# API Routes
@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Diabetes Prediction API",
        "version": "1.0.0",
        "status": "active" if model is not None else "model_not_loaded",
        "endpoints": {
            "predict": "/predict",
            "health": "/health", 
            "model_info": "/model-info",
            "docs": "/docs"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy" if all([model, scaler, feature_names]) else "unhealthy",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None,
        "features_loaded": feature_names is not None,
        "feature_count": len(feature_names) if feature_names else 0
    }

@app.post("/predict", response_model=DiabetesPrediction)
async def predict_diabetes(input_data: DiabetesInput):
    """
    Predict diabetes risk based on patient medical data
    """
    if not all([model, scaler, feature_names]):
        raise HTTPException(
            status_code=500, 
            detail="Model components not loaded. Please check server logs."
        )
    
    try:
        # Input validation
        if not input_data.gender.lower() in ["male", "female"]:
            raise ValueError("Gender must be 'Male' or 'Female'")
        
        if not 0 <= input_data.age <= 120:
            raise ValueError("Age must be between 0 and 120")
            
        if input_data.hypertension not in [0, 1]:
            raise ValueError("Hypertension must be 0 or 1")
            
        if input_data.heart_disease not in [0, 1]:
            raise ValueError("Heart disease must be 0 or 1")
            
        if not 10 <= input_data.bmi <= 50:
            raise ValueError("BMI must be between 10 and 50")
            
        if not 3 <= input_data.HbA1c_level <= 15:
            raise ValueError("HbA1c level must be between 3 and 15")
            
        if not 50 <= input_data.blood_glucose_level <= 400:
            raise ValueError("Blood glucose level must be between 50 and 400")

        # Prepare input features
        gender_encoded = 1 if input_data.gender.lower() == "male" else 0
        
        # Handle smoking history - exact categories from your training
        smoking_categories = ["No Info", "current", "ever", "former", "never", "not current"]
        smoking_encoded = [0] * 6  # Initialize all to 0
        
        # Set appropriate smoking category
        if input_data.smoking_history in smoking_categories:
            idx = smoking_categories.index(input_data.smoking_history)
            smoking_encoded[idx] = 1
        else:
            # Default to "never" if unknown category
            smoking_encoded[4] = 1  # "never" is at index 4
            logger.warning(f"Unknown smoking history '{input_data.smoking_history}'. Using 'never' as default.")
        
        # Create feature array in exact training order
        input_features = [
            gender_encoded,                    # gender
            input_data.age,                   # age
            input_data.hypertension,          # hypertension  
            input_data.heart_disease,         # heart_disease
            input_data.bmi,                   # bmi
            input_data.HbA1c_level,          # HbA1c_level
            input_data.blood_glucose_level,   # blood_glucose_level
            smoking_encoded[0],               # smoking_No Info
            smoking_encoded[1],               # smoking_current
            smoking_encoded[2],               # smoking_ever
            smoking_encoded[3],               # smoking_former
            smoking_encoded[4],               # smoking_never
            smoking_encoded[5]                # smoking_not current
        ]
        
        # Convert to numpy array
        input_array = np.array([input_features])
        logger.info(f"Input array shape: {input_array.shape}")
        
        # Scale features
        input_scaled = scaler.transform(input_array)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1]
        
        # Determine risk level and message
        if probability < 0.3:
            risk_level = "Low"
            confidence = "High"
            message = "Low risk of diabetes. Maintain healthy lifestyle habits including regular exercise and balanced diet."
        elif probability < 0.7:
            risk_level = "Moderate"
            confidence = "Medium"
            message = "Moderate risk of diabetes. Consider lifestyle improvements and consult healthcare provider for monitoring."
        else:
            risk_level = "High"
            confidence = "High"
            message = "High risk of diabetes detected. Immediate consultation with healthcare provider recommended."
        
        risk_percentage = f"{probability * 100:.1f}%"
        
        logger.info(f"Prediction completed: {prediction}, Probability: {probability:.4f}")
        
        return DiabetesPrediction(
            prediction=int(prediction),
            probability=round(float(probability), 4),
            risk_level=risk_level,
            risk_percentage=risk_percentage,
            message=message,
            confidence=confidence
        )
        
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=f"Input validation error: {str(ve)}")
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.get("/model-info")
async def get_model_info():
    """Get information about the loaded model"""
    if not model:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    return {
        "model_type": type(model).__name__,
        "model_parameters": getattr(model, 'get_params', lambda: {})(),
        "features": feature_names if feature_names else "Not available",
        "feature_count": len(feature_names) if feature_names else 0,
        "smoking_categories": ["No Info", "current", "ever", "former", "never", "not current"],
        "input_format": {
            "gender": "Male or Female",
            "age": "float (0-120)",
            "hypertension": "int (0 or 1)", 
            "heart_disease": "int (0 or 1)",
            "bmi": "float (10-50)",
            "HbA1c_level": "float (3-15)",
            "blood_glucose_level": "float (50-400)",
            "smoking_history": "never/former/current/not current/ever/No Info"
        }
    }

# Error handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
    return {"error": "Endpoint not found", "available_endpoints": ["/", "/predict", "/health", "/model-info", "/docs"]}

@app.exception_handler(500)
async def internal_error_handler(request, exc):
    return {"error": "Internal server error", "message": "Please check server logs for details"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860, log_level="info")

