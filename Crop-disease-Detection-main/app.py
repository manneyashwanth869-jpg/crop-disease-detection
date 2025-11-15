from flask import Flask, render_template, request, jsonify
import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load the trained model
MODEL_PATH = 'model/ensemble_model.h5'
ensemble_model = load_model(MODEL_PATH)
ensemble_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Load class names
DATASET_DIR = "model/dataset"
class_names = sorted(os.listdir(DATASET_DIR)) if os.path.exists(DATASET_DIR) else []

def preprocess_image(image_path):
    IMG_HEIGHT, IMG_WIDTH = 224, 224
    img = load_img(image_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
    img = img_to_array(img) / 255.0  # Normalize
    img = np.expand_dims(img, axis=0)  # Add batch dimension
    return img

@app.route('/')
def index():
    return render_template('index.html')


# Add this suggestion dictionary before your routes
# Mapping of raw model classes to readable names and suggestions
SUGGESTIONS = {
    # ------------------------ APPLE ------------------------
    "Apple___Apple_scab": {
        "name": "Apple Scab (Venturia inaequalis)",
        "description": "Apple scab is a fungal disease caused by Venturia inaequalis. It causes dark, olive-green spots on leaves, fruit, and young twigs, leading to early leaf drop and deformed fruits.",
        "suggestion": (
            "1. Prune and destroy all infected leaves and fruit to reduce fungal spores.\n"
            "2. Use fungicides containing captan, mancozeb, or myclobutanil during early spring.\n"
            "3. Ensure proper air circulation by pruning dense branches.\n"
            "4. Avoid overhead irrigation to reduce leaf wetness."
        )
    },

    "Apple___Black_rot": {
        "name": "Black Rot (Botryosphaeria obtusa)",
        "description": "A fungal infection affecting leaves, fruit, and bark. It causes circular black lesions and mummified fruit that persist on trees.",
        "suggestion": (
            "1. Remove and burn infected branches and mummified fruit.\n"
            "2. Apply fungicides like thiophanate-methyl or copper-based sprays.\n"
            "3. Prune trees in dry weather to avoid spreading spores.\n"
            "4. Maintain orchard sanitation and avoid tree wounds."
        )
    },

    "Apple___Cedar_apple_rust": {
        "name": "Cedar Apple Rust (Gymnosporangium juniperi-virginianae)",
        "description": "A fungal disease that alternates between apple and cedar/juniper trees. Orange or rust-colored spots appear on apple leaves and fruit.",
        "suggestion": (
            "1. Remove nearby cedar or juniper trees within 300 meters.\n"
            "2. Spray fungicides such as propiconazole or myclobutanil in early spring.\n"
            "3. Prune infected branches and rake fallen leaves.\n"
            "4. Choose resistant apple varieties for future planting."
        )
    },

    "Apple___healthy": {
        "name": "Healthy Apple Leaf",
        "description": "No visible signs of disease or nutrient deficiency.",
        "suggestion": (
            "1. Continue regular monitoring and maintain good orchard hygiene.\n"
            "2. Apply balanced NPK fertilizers and micronutrients like zinc and boron.\n"
            "3. Water adequately but avoid overwatering.\n"
            "4. Regularly prune for sunlight and airflow."
        )
    },

    # ------------------------ CHERRY ------------------------
    "Cherry_(including_sour)_Powdery_mildew": {
        "name": "Powdery Mildew (Podosphaera clandestina)",
        "description": "White, powdery fungal growth appears on the surface of young leaves, shoots, and fruit, leading to curling and stunted growth.",
        "suggestion": (
            "1. Prune infected shoots and ensure good air movement.\n"
            "2. Apply sulfur-based or neem oil fungicides early in the infection.\n"
            "3. Avoid overhead watering to minimize leaf wetness.\n"
            "4. Maintain soil health and balanced nitrogen levels."
        )
    },

    "Cherry_(including_sour)_healthy": {
        "name": "Healthy Cherry Leaf",
        "description": "Leaves are vibrant green and free of any white or brown patches.",
        "suggestion": (
            "1. Keep the area around trees weed-free.\n"
            "2. Apply organic compost and maintain proper soil pH.\n"
            "3. Regular pruning and pest monitoring will ensure plant health."
        )
    },

    # ------------------------ GRAPE ------------------------
    "Grape___Black_rot": {
        "name": "Black Rot (Guignardia bidwellii)",
        "description": "Fungal infection causing brown spots on leaves with black margins and shriveled 'mummy' fruits.",
        "suggestion": (
            "1. Remove and destroy infected leaves and mummified berries.\n"
            "2. Apply fungicides containing mancozeb, myclobutanil, or ziram.\n"
            "3. Provide proper canopy pruning for airflow.\n"
            "4. Rotate fungicides to prevent resistance."
        )
    },

    "Grape__Esca(Black_Measles)": {
        "name": "Esca / Black Measles (Phaeomoniella chlamydospora)",
        "description": "A complex fungal disease causing dark streaks in wood, yellow spots on leaves, and shriveled berries.",
        "suggestion": (
            "1. Remove and burn infected vines or trunks.\n"
            "2. Avoid wounding vines during pruning.\n"
            "3. Apply sodium arsenite or systemic fungicides in early season.\n"
            "4. Maintain soil moisture and avoid water stress."
        )
    },

    "Grape__Leaf_blight(Isariopsis_Leaf_Spot)": {
        "name": "Leaf Blight (Isariopsis Leaf Spot)",
        "description": "Spots with grayish centers and dark brown margins form on leaves, reducing photosynthesis and vigor.",
        "suggestion": (
            "1. Remove infected leaves immediately.\n"
            "2. Apply copper hydroxide or chlorothalonil-based fungicides.\n"
            "3. Improve soil drainage and avoid overcrowding.\n"
            "4. Use disease-free planting material."
        )
    },

    "Grape___healthy": {
        "name": "Healthy Grape Leaf",
        "description": "Leaves are deep green and flexible without discoloration.",
        "suggestion": (
            "1. Maintain proper vine spacing for air circulation.\n"
            "2. Apply balanced fertilizers and mulch the soil.\n"
            "3. Inspect vines regularly for early signs of fungal infection."
        )
    },

    # ------------------------ PEACH ------------------------
    "Peach___Bacterial_spot": {
        "name": "Bacterial Spot (Xanthomonas campestris pv. pruni)",
        "description": "Causes small, dark, sunken spots on leaves and fruit, leading to leaf drop and poor fruit quality.",
        "suggestion": (
            "1. Remove infected leaves and twigs.\n"
            "2. Apply copper-based bactericides before bud break.\n"
            "3. Avoid working with wet foliage.\n"
            "4. Choose resistant varieties for replanting."
        )
    },

    "Peach___healthy": {
        "name": "Healthy Peach Leaf",
        "description": "Vibrant green leaves without any spots or curling.",
        "suggestion": (
            "1. Maintain soil fertility using compost or organic manure.\n"
            "2. Prune annually to increase sunlight penetration.\n"
            "3. Monitor regularly for pests like aphids and borers."
        )
    },

    # ------------------------ PEPPER (BELL) ------------------------
    "Pepper,bell__Bacterial_spot": {
        "name": "Bacterial Spot (Xanthomonas campestris pv. vesicatoria)",
        "description": "Water-soaked lesions appear on leaves, later turning brown and dry, often leading to defoliation.",
        "suggestion": (
            "1. Use disease-free seeds and resistant cultivars.\n"
            "2. Apply copper-based sprays weekly during wet seasons.\n"
            "3. Avoid handling wet plants and practice crop rotation.\n"
            "4. Remove debris after harvest to prevent carryover."
        )
    },

    "Pepper,bell__healthy": {
        "name": "Healthy Bell Pepper Leaf",
        "description": "Shiny green leaves without blemishes or yellowing.",
        "suggestion": (
            "1. Maintain balanced watering and ensure soil drainage.\n"
            "2. Apply organic fertilizers or compost tea.\n"
            "3. Monitor for early signs of bacterial or viral infection.\n"
            "4. Use mulch to regulate soil temperature and moisture."
        )
    }
}

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})
    
    if file:
        file_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(file_path)
        
        image = preprocess_image(file_path)
        prediction = ensemble_model.predict(image)
        predicted_class_index = np.argmax(prediction)
        predicted_raw_class = class_names[predicted_class_index] if class_names else 'Unknown'
        
        # Get readable name and suggestion
        result = SUGGESTIONS.get(predicted_raw_class, {
            "name": predicted_raw_class.replace("_", " ").replace("-", " "),
            "suggestion": "No specific suggestion available."
        })
        
        return jsonify({
            'class': result["name"],
            'suggestion': result["suggestion"],
            'image_url': file_path
        })



if __name__ == '__main__':
    app.run(debug=True)
