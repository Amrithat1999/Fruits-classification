

import os
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import tensorflow as tf

app = Flask(__name__)

# Load the saved model
model = tf.keras.models.load_model('fruits8.h5')

def preprocess_image(image_path):
    # Load and preprocess a single image
    img = load_img(image_path, target_size=(224, 224))
    img = img_to_array(img)
    img = img / 255.0  # Normalize pixel values
    img = np.expand_dims(img, axis=0)  # Add batch dimension
    return img

# Define your class labels
labels = {0: 'Apple', 1: 'Banana', 2: 'Grape', 3: 'Mango', 4: 'Strawberry', 5: 'chickoo fruit',
           6: 'kiwi fruit', 7: 'orange fruit'}

# Create a directory for temporarily storing uploaded files
UPLOAD_FOLDER = 'temp'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # Check if the post request has the file part
        if 'image' not in request.files:
            return redirect(request.url)

        file = request.files['image']
        # If the user does not select a file, the browser submits an empty file without a filename
        if file.filename == '':
            return redirect(request.url)

        if file:
            # Save the uploaded file to the upload folder
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)

            # Preprocess the uploaded image
            processed_image = preprocess_image(file_path)

            # Perform prediction on the preprocessed image using the loaded model
            predictions = model.predict(processed_image)
            predicted_class_index = np.argmax(predictions)

            # Get the predicted class label
            predicted_class = labels[predicted_class_index]

            # Fetch gram value entered by the user
            location = float(request.form['gram']) if 'gram' in request.form else 1.0

            # Calculate calories based on predicted class
            if predicted_class == 'Mango':
                calory = (location*60)/100
            elif predicted_class == 'Grape':
                calory = (location*67)/100
            elif predicted_class=='chickoo fruit':
                calory= (location*83)/100
            elif predicted_class=='Strawberry':
                calory= (location*33)/100
            elif predicted_class=='Banana':
                calory= (location*89)/100                       
            elif predicted_class=='kiwi fruit':
                calory= (location*61)/100
            elif predicted_class=='orange fruit':
                calory= (location*47)/100
            elif predicted_class=='Apple':
                calory= (location*52)/100                 
            # Add other elif conditions for remaining fruits...

            return render_template('index.html', prediction=predicted_class, calory=calory)

    return render_template('index.html', prediction=None)

if __name__ == '__main__':
    app.run(debug=True)
