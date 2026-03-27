import os
import uuid
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
from predict import predict

# Initialize Flask app
app = Flask(__name__)

# Enable CORS for the React frontend (running on different port by default like 5173 or 3000)
CORS(app)

# Configuration for temporary file uploads
UPLOAD_FOLDER = os.path.join(os.getcwd(), 'tmp_uploads')
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB limit
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/health', methods=['GET'])
def health_check():
    """Simple health check endpoint."""
    return jsonify({"status": "ok", "message": "Banana Disease ML API is running!"}), 200

@app.route('/api/predict', methods=['POST'])
def predict_endpoint():
    """Endpoint to receive an image and return the ML prediction."""
    # 1. Check if the post request has the file part
    if 'file' not in request.files:
        return jsonify({"success": False, "error": "No file part in the request"}), 400
        
    file = request.files['file']
    
    # 2. If user does not select file, browser might submit an empty part without filename
    if file.filename == '':
        return jsonify({"success": False, "error": "No selected file"}), 400
        
    # 3. Handle specific accepted extensions and predict
    if file and allowed_file(file.filename):
        # Create a unique filename to prevent collisions in 'tmp_uploads'
        ext = file.filename.rsplit('.', 1)[1].lower()
        unique_filename = f"{uuid.uuid4().hex}.{ext}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        
        try:
            # Save the file temporarily
            file.save(filepath)
            
            # Run inference through the compiled module
            result = predict(filepath, model_type="vgg16")
            
            # Clean up temporary image
            if os.path.exists(filepath):
                os.remove(filepath)
                
            if result.get("success"):
                return jsonify(result), 200
            else:
                return jsonify(result), 500
                
        except Exception as e:
            # Emergency cleanup
            if os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({"success": False, "error": str(e)}), 500
            
    return jsonify({"success": False, "error": "File type not allowed. Please upload JPG or PNG."}), 400

if __name__ == '__main__':
    # Starts the API server (will boot on localhost:5000)
    print("Starting Flask API for Banana Plant Disease Detection...")
    app.run(host='0.0.0.0', port=5000, debug=True)
