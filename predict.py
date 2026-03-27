import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_preprocess
import os

# Configuration
MODEL_PATH = "best_banana_model.h5"  # This should point to your best model file
IMAGE_SIZE = (224, 224)

# Disease classes in alphabetical order (same as Training `train_gen.class_indices.keys()`)
CLASSES = [
    "banana_healthy_leaf",
    "black_sigatoka",
    "bract_mosaic_virus",
    "insect_pest",
    "moko_disease",
    "panama_disease",
    "yellow_sigatoka"
]

# Provide readable display names
CLASS_DISPLAY_NAMES = {
    "banana_healthy_leaf": "Healthy Leaf",
    "black_sigatoka": "Black Sigatoka",
    "bract_mosaic_virus": "Bract Mosaic Virus",
    "insect_pest": "Insect Pest",
    "moko_disease": "Moko Disease",
    "panama_disease": "Panama Disease",
    "yellow_sigatoka": "Yellow Sigatoka"
}

# Lazy loading of model to ensure fast backend startup
_model = None

def load_prediction_model():
    """Loads and caches the model."""
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
        _model = tf.keras.models.load_model(MODEL_PATH)
    return _model

def preprocess_image(image_path, model_type="vgg16"):
    """
    Loads and preprocesses an image for prediction.
    Uses VGG16 preprocessing by default.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at {image_path}")
        
    img = load_img(image_path, target_size=IMAGE_SIZE)
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) # Add batch dimension
    
    if model_type == "vgg16":
        img_array = vgg_preprocess(img_array)
    elif model_type == "cnn":
        img_array = img_array / 255.0  # Custom CNN normalization seen in training script
    
    return img_array

def predict(image_path, model_type="vgg16"):
    """
    Predicts the banana plant disease from an image.
    
    Args:
        image_path (str): Path to the image file.
        model_type (str): Type of model prep ('vgg16' or 'cnn').
    
    Returns:
        dict: A dictionary containing the prediction results.
            - class_id: Exact string class from dataset
            - class_name: Human readable name
            - confidence: Confidence score (0 to 1)
            - probabilities: Dictionary of all class probabilities
    """
    try:
        model = load_prediction_model()
        img_array = preprocess_image(image_path, model_type=model_type)
        
        # Predict
        predictions = model.predict(img_array, verbose=0)[0]
        predicted_class_idx = np.argmax(predictions)
        confidence = float(predictions[predicted_class_idx])
        
        predicted_class_id = CLASSES[predicted_class_idx]
        predicted_class_name = CLASS_DISPLAY_NAMES[predicted_class_id]
        
        # Probabilities dictionary
        probs_dict = {
            CLASS_DISPLAY_NAMES[CLASSES[i]]: float(predictions[i]) 
            for i in range(len(CLASSES))
        }
        
        return {
            "success": True,
            "class_id": predicted_class_id,
            "class_name": predicted_class_name,
            "confidence": confidence,
            "probabilities": probs_dict
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }

if __name__ == "__main__":
    # Test block
    print("Banana Disease Prediction Module")
    print("Call predict(image_path) in your backend API.")
