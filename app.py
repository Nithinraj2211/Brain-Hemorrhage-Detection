from flask import Flask, render_template, request
import os
import socket
import cv2
import h5py
import numpy as np
import joblib
import tensorflow as tf
from tensorflow.keras.preprocessing.image import img_to_array
from werkzeug.utils import secure_filename

# -----------------------------
# Flask Configuration
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'static', 'uploads')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# -----------------------------
# Load SVM Models
# -----------------------------
svm_model = joblib.load(os.path.join(BASE_DIR, 'models', 'svm_model_linear_pca.pkl'))
scaler = joblib.load(os.path.join(BASE_DIR, 'models', 'scaler.pkl'))
pca = joblib.load(os.path.join(BASE_DIR, 'models', 'pca.pkl'))
le = joblib.load(os.path.join(BASE_DIR, 'models', 'label_encoder.pkl'))

# -----------------------------
# Load GAN / VGG Model
# -----------------------------
# -----------------------------

def load_gan_weights_from_h5(model, weights_path):
    checkpoint_map = {
        'conv2d': 'conv2d',
        'conv2d_1': 'conv2d_2',
        'dense_7': 'dense',
        'dense_8': 'dense_2',
    }

    with h5py.File(weights_path, 'r') as f:
        for layer in model.layers:
            checkpoint_name = checkpoint_map.get(layer.name)
            if checkpoint_name is None:
                continue

            h5_key = f'_layer_checkpoint_dependencies\\{checkpoint_name}'
            if h5_key not in f:
                raise ValueError(f'Checkpoint key not found for layer: {checkpoint_name}')

            group = f[h5_key]['vars']
            weights = [group['0'][()], group['1'][()]]
            layer.set_weights(weights)


gan_model = None
gan_available = False
try:
    with open(os.path.join(BASE_DIR, 'models', 'model_vgg.json'), 'r') as f:
        gan_model = tf.keras.models.model_from_json(f.read())
    load_gan_weights_from_h5(gan_model, os.path.join(BASE_DIR, 'models', 'model_vgg.weights.h5'))
    gan_available = True
    print('Loaded GAN/VGG model successfully')
except Exception as e:
    gan_model = None
    gan_available = False
    print('WARNING: GAN/VGG model unavailable:', e)

# -----------------------------
# Image Preprocessing
# -----------------------------
def preprocess_svm(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Invalid image file")

    # 🔥 MUST MATCH TRAINING SIZE: 90 × 90
    img = cv2.resize(img, (90, 90))
    img = img.flatten().reshape(1, -1)  # (1, 8100)
    img = scaler.transform(img)
    img = pca.transform(img)
    return img

def preprocess_gan(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Invalid image file")

    img = cv2.resize(img, (150,150))
    img = img_to_array(img) / 255.0
    return np.expand_dims(img, axis=0)

# -----------------------------
# Routes
# -----------------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # -------- Image Upload --------
        file = request.files['image']
        filename = secure_filename(file.filename)
        path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(path)

        # -------- SVM Prediction --------
        svm_input = preprocess_svm(path)
        svm_pred = svm_model.predict(svm_input)[0]
        svm_class = le.inverse_transform([svm_pred])[0]

        if hasattr(svm_model, "predict_proba"):
            svm_probs = svm_model.predict_proba(svm_input)[0]
            svm_conf = round(np.max(svm_probs) * 100, 2)
        else:
            svm_conf = 100.0

        # -------- GAN Prediction --------
        if gan_available and gan_model is not None:
            try:
                gan_input = preprocess_gan(path)
                gan_probs = gan_model.predict(gan_input)
                if gan_probs.ndim == 2:
                    gan_probs = gan_probs[0]

                if gan_probs.shape[0] >= 2:
                    gan_probs = gan_probs[:2]
                    class_names = ["Hemorrhagic", "NORMAL"]
                    gan_index = np.argmax(gan_probs)
                    gan_class = class_names[gan_index]
                    gan_conf = round(np.max(gan_probs) * 100, 2)
                else:
                    gan_class = "Unavailable"
                    gan_conf = 0.0
            except Exception as inner_e:
                print('WARNING: GAN prediction failed:', inner_e)
                gan_class = "Unavailable"
                gan_conf = 0.0
        else:
            gan_class = "Unavailable"
            gan_conf = 0.0

        return render_template(
            'result.html',
            image=filename,
            svm_class=svm_class,
            svm_conf=svm_conf,
            gan_class=gan_class,
            gan_conf=gan_conf
        )

    except Exception as e:
        print("ERROR:", e)
        return f"""
        <h2>Internal Server Error</h2>
        <p>{e}</p>
        <a href="/">Go Back</a>
        """

# -----------------------------
# Runtime Helpers
# -----------------------------

def find_free_port(start_port=5000, max_port=5100):
    for port in range(start_port, max_port):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(('127.0.0.1', port))
                return port
            except OSError:
                continue
    raise OSError(f'No free port found in range {start_port}-{max_port}')

# -----------------------------
# Run App
# -----------------------------
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    try:
        app.run(debug=False, port=port)
    except OSError as e:
        if 'Address already in use' in str(e):
            fallback_port = find_free_port(port + 1)
            print(f'Port {port} is in use. Starting on port {fallback_port} instead.')
            app.run(debug=False, port=fallback_port)
        else:
            raise
