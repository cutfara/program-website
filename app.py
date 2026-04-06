import tensorflow as tf
from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Flatten, Dense, GlobalAveragePooling2D, GlobalMaxPooling2D, Layer, Activation, Multiply, Reshape, Conv2D, Add, Concatenate
from tensorflow.keras import backend as K
from PIL import Image
import numpy as np
import os

# CBAM Layer
class CBAM(Layer):
    def __init__(self, filters, ratio=8, **kwargs):
        super(CBAM, self).__init__(**kwargs)
        self.filters = filters
        self.ratio = ratio

    def build(self, input_shape):
        self.channel_avg_pool = GlobalAveragePooling2D()
        self.channel_max_pool = GlobalMaxPooling2D()
        self.shared_dense_1 = Dense(self.filters // self.ratio, activation='relu', use_bias=False)
        self.shared_dense_2 = Dense(self.filters, activation='sigmoid', use_bias=False)
        self.conv = Conv2D(1, kernel_size=7, strides=1, padding='same', activation='sigmoid', use_bias=False)
        super(CBAM, self).build(input_shape)

    def call(self, inputs):
        # Channel Attention
        avg_pool = self.channel_avg_pool(inputs)
        max_pool = self.channel_max_pool(inputs)
        avg_out = self.shared_dense_2(self.shared_dense_1(avg_pool))
        max_out = self.shared_dense_2(self.shared_dense_1(max_pool))
        channel_attention = Add()([avg_out, max_out])
        channel_attention = Activation('sigmoid')(channel_attention)
        channel_attention = Reshape((1, 1, self.filters))(channel_attention)
        channel_refined = Multiply()([inputs, channel_attention])

        # Spatial Attention
        avg_pool_spatial = tf.reduce_mean(channel_refined, axis=-1, keepdims=True)
        max_pool_spatial = tf.reduce_max(channel_refined, axis=-1, keepdims=True)
        spatial_attention = self.conv(Concatenate(axis=-1)([avg_pool_spatial, max_pool_spatial]))
        refined_output = Multiply()([channel_refined, spatial_attention])

        return refined_output

# Flask App Initialization
app = Flask(__name__)
app.secret_key = 'your_secret_key'

# Load Pretrained Models
model_paths = {
    'jeruk': 'model_VGG19_dengan_CBAM_jeruk.keras',
    'kentang': 'model_VGG19_dengan_CBAM_kentang.keras',
    'pisang' : 'model_VGG19_dengan_CBAM_pisang.keras'
}

models = {}
for key, path in model_paths.items():
    try:
        models[key] = load_model(path, custom_objects={'CBAM': CBAM})
    except Exception as e:
        print(f"Error loading model {key}: {e}")
        models[key] = None

# Kelas Label untuk masing-masing model
CLASS_LABELS = {
    'jeruk': {0: 'blackspot', 1: 'canker', 2: 'greening', 3: 'healthy', 4: 'young_healthy'},
    'kentang': {0: 'Early_Blight', 1: 'Healthy', 2: 'Late_Blight'},
    'pisang': {0: 'cordana', 1: 'healthy', 2: 'Pestalotiopsis', 3: 'sigatoka'}
}

# Function to Classify Images
def classify_image(image_path, model_name):
    img = Image.open(image_path).convert('RGB').resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    model = models.get(model_name)
    if model is not None:
        predictions = model.predict(img_array)
        class_index = np.argmax(predictions, axis=1)[0]
        confidence = predictions[0][class_index]

        # Thresholding based on confidence
        threshold = 0.4
        if confidence < threshold:
            return "Kelas Tidak Dikenal", confidence, predictions[0]
        
        return CLASS_LABELS[model_name].get(class_index, "Kelas Tidak Dikenal"), confidence, predictions[0]
    else:
        return "Model tidak tersedia", 0.0, [0]*len(CLASS_LABELS[model_name])

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/classify', methods=['GET', 'POST'])
def classify():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash("No file part", "danger")
            return redirect(request.url)

        file = request.files['file']
        if file.filename == '':
            flash("No selected file", "danger")
            return redirect(request.url)

        # Validasi ekstensi file
        if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            flash("Invalid file type. Please upload a PNG or JPG image.", "danger")
            return redirect(request.url)

        # Simpan file
        image_path = os.path.join('static/images', file.filename)
        file.save(image_path)

        # Menentukan model berdasarkan pilihan pengguna
        model_name = request.form.get('jenis_gambar', 'jeruk')  # Default ke 'jeruk'

        # Lakukan klasifikasi gambar
        label, confidence, probabilities = classify_image(image_path, model_name)
        uploaded_image_url = url_for('uploaded_file', filename=file.filename)

        return render_template(
            'classify.html',
            filename=file.filename,
            result=label,
            confidence=f"{confidence * 100:.2f}%",
            probabilities=probabilities,
            class_labels=CLASS_LABELS[model_name],
            uploaded_image_url=uploaded_image_url,
            selected_model=model_name  # Menambahkan model yang dipilih
        )
    return render_template('classify.html', class_labels=CLASS_LABELS['jeruk'], selected_model='jeruk')  # Menyimpan model default

@app.route('/info')
def apk_info():
    return render_template('info.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory('static/images', filename)

if __name__ == '__main__':
    os.makedirs('static/images', exist_ok=True)
    app.run(debug=True)