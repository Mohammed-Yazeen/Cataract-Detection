from flask import Flask, render_template, request, jsonify, flash, redirect, url_for, session
import os
from werkzeug.utils import secure_filename
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import cv2
import logging
import shutil
from auth import auth, init_app, login_required, get_db_connection
import sqlite3

# Configure logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Configuration
app.config['SECRET_KEY'] = 'your-secret-key-here'  # Replace with a real secret key
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['EXPLANATION_FOLDER'] = 'static/explanations'
app.config['MODEL_FOLDER'] = 'model'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# Ensure folders exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['EXPLANATION_FOLDER'], exist_ok=True)
os.makedirs(app.config['MODEL_FOLDER'], exist_ok=True)

# Register the auth blueprint and initialize the database
app.register_blueprint(auth, url_prefix='/auth')
init_app(app)

# Define the init_db function
def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Add new columns if they don't exist
    try:
        cursor.execute("ALTER TABLE users ADD COLUMN doctor_type TEXT DEFAULT NULL")
        print("Added doctor_type column")
    except Exception as e:
        print(f"doctor_type column: {e}")
    
    try:
        cursor.execute("ALTER TABLE users ADD COLUMN years_worked INTEGER DEFAULT NULL")
        print("Added years_worked column")
    except Exception as e:
        print(f"years_worked column: {e}")
    
    conn.commit()
    conn.close()

# Initialize the database with new columns
init_db()

def clear_folders():
    """Clear all files in the uploads and explanations directories"""
    folders = [app.config['UPLOAD_FOLDER'], app.config['EXPLANATION_FOLDER']]
    for folder in folders:
        if os.path.exists(folder):  # Check if folder exists first
            for filename in os.listdir(folder):
                file_path = os.path.join(folder, filename)
                try:
                    if os.path.isfile(file_path):
                        os.unlink(file_path)
                    elif os.path.isdir(file_path):
                        shutil.rmtree(file_path)
                    logger.debug(f"Deleted: {file_path}")
                except Exception as e:
                    logger.error(f"Error deleting {file_path}: {str(e)}")

# Clear folders on startup
clear_folders()

# Load the model
try:
    model_path = os.path.join(app.config['MODEL_FOLDER'], 'cataract_classification_inceptionV3_upadated.h5')
    logger.info(f"Loading model from: {model_path}")
    
    if not os.path.exists(model_path):
        logger.warning(f"Model file not found at: {model_path}")
        model = None
    else:
        model = tf.keras.models.load_model(model_path, compile=False)
        logger.info("Model loaded successfully")
except Exception as e:
    logger.error(f"Error loading model: {str(e)}")
    model = None

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
classes = ['immature', 'mature', 'normal']  # Changed order to match model's training

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def home():
    if 'user_id' not in session:
        return redirect(url_for('auth.login'))
    return redirect(url_for('dashboard'))

@app.route('/dashboard')
@login_required
def dashboard():
    if model is None:
        flash('Warning: Model not loaded. Some features may not be available.', 'warning')
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    try:
        logger.debug("Starting prediction request")
        
        # Clear previous files
        clear_folders()
        logger.debug("Cleared previous files")
        
        if 'file' not in request.files:
            logger.warning("No file part in request")
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            logger.warning("No selected file")
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            logger.warning(f"Invalid file type: {file.filename}")
            return jsonify({'error': 'Invalid file type'}), 400
            
        try:
            # Save original file to uploads folder
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            logger.debug(f"File saved to {filepath}")
            
            # Preprocess image
            img = load_img(filepath, target_size=(224, 224))
            img_array = img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = img_array / 255.0
            logger.debug(f"Image preprocessed, shape: {img_array.shape}")
            
            # Make prediction
            predictions = model.predict(img_array)
            predicted_class_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class_idx])
            logger.debug(f"Prediction made: class {predicted_class_idx} ({classes[predicted_class_idx]}), confidence {confidence}")
            
            # Generate Grad-CAM
            try:
                heatmap = grad_cam(model, img_array, predicted_class_idx)
                logger.debug("Grad-CAM generated successfully")
                
                # Original image for overlay
                original_img = cv2.imread(filepath)
                if original_img is None:
                    raise ValueError("Failed to load image for overlay")
                original_img = cv2.resize(original_img, (224, 224))
                
                # Create heatmap overlay
                heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
                superimposed_img = cv2.addWeighted(original_img, 0.6, heatmap_colored, 0.4, 0)
                
                # Save visualization to explanations folder
                grad_cam_filename = f'grad_cam_{filename}'
                grad_cam_path = os.path.join(app.config['EXPLANATION_FOLDER'], grad_cam_filename)
                cv2.imwrite(grad_cam_path, superimposed_img)
                logger.debug(f"Visualization saved to {grad_cam_path}")
                
            except Exception as e:
                logger.error(f"Error in Grad-CAM generation: {str(e)}")
                grad_cam_filename = None
            
            return jsonify({
                'class': classes[predicted_class_idx],
                'confidence': f"{confidence:.2%}",
                'original_image': f"/static/uploads/{filename}",
                'grad_cam_image': f"/static/explanations/{grad_cam_filename}" if grad_cam_filename else None
            })
            
        except Exception as e:
            logger.error(f"Error processing file: {str(e)}")
            return jsonify({'error': f'Error processing file: {str(e)}'}), 500
            
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        return jsonify({'error': 'An unexpected error occurred'}), 500

def grad_cam(model, img_array, class_idx):
    logger.debug("Starting Grad-CAM generation")
    try:
        # Get the last convolutional layer
        last_conv_layer = model.get_layer('mixed10')
        
        grad_model = tf.keras.models.Model(
            [model.inputs], 
            [last_conv_layer.output, model.output]
        )
        
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            class_channel = predictions[:, class_idx]
        
        grads = tape.gradient(class_channel, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Convert to numpy for multiplication
        conv_outputs_np = conv_outputs.numpy()[0]
        pooled_grads_np = pooled_grads.numpy()
        
        for i in range(pooled_grads_np.shape[-1]):
            conv_outputs_np[:, :, i] *= pooled_grads_np[i]
        
        heatmap = np.mean(conv_outputs_np, axis=-1)
        heatmap = np.maximum(heatmap, 0)
        heatmap /= np.max(heatmap) if np.max(heatmap) != 0 else 1
        
        # Resize heatmap to match input image size (224x224)
        heatmap = cv2.resize(heatmap, (224, 224))
        logger.debug("Grad-CAM generated successfully")
        
        return heatmap
        
    except Exception as e:
        logger.error(f"Error in Grad-CAM generation: {str(e)}")
        raise

@app.route('/profile', methods=['GET', 'POST'])
@login_required
def profile():
    conn = get_db_connection()
    cursor = conn.cursor()
    
    if request.method == 'POST':
        doctor_type = request.form.get('doctor_type')
        years_worked = request.form.get('years_worked')
        
        print(f"Received form data - doctor_type: {doctor_type}, years_worked: {years_worked}")  # Debug print
        
        try:
            # Print the current user ID
            print(f"Current user ID: {session['user_id']}")
            
            # First, let's check if the columns exist
            cursor.execute("PRAGMA table_info(users)")
            columns = cursor.fetchall()
            print("Table columns:", columns)  # Debug print
            
            # Now try to update
            cursor.execute('''
                UPDATE users 
                SET doctor_type = ?, years_worked = ? 
                WHERE id = ?
            ''', (doctor_type, years_worked, session['user_id']))
            conn.commit()
            flash('Profile updated successfully!', 'success')
            
        except Exception as e:
            conn.rollback()  # Rollback the transaction in case of error
            flash(f'Error updating profile: {str(e)}', 'error')
            print(f"Database error: {e}")  # Debug print
    
    # Get updated user information
    cursor.execute('SELECT * FROM users WHERE id = ?', (session['user_id'],))
    user = cursor.fetchone()
    conn.close()
    
    return render_template('profile.html', user=user)

@app.route('/logout')
@login_required
def logout():
    session.clear()
    flash('You have been logged out successfully.', 'success')
    return redirect(url_for('auth.login'))

@app.route('/update_profile', methods=['POST'])
@login_required
def update_profile():
    doctor_type = request.form.get('doctor_type')
    years_worked = request.form.get('years_worked')
    
    if not doctor_type or not years_worked:
        flash('Please fill in all fields', 'error')
        return redirect(url_for('profile'))
    
    try:
        years_worked = int(years_worked)
        if years_worked < 0 or years_worked > 50:
            flash('Years of experience must be between 0 and 50', 'error')
            return redirect(url_for('profile'))
            
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute('''
            UPDATE users 
            SET doctor_type = ?, years_worked = ? 
            WHERE id = ?''', 
            (doctor_type, years_worked, session['user_id']))
        conn.commit()
        conn.close()
        
        flash('Profile updated successfully!', 'success')
    except ValueError:
        flash('Invalid years of experience value', 'error')
    except Exception as e:
        flash('An error occurred while updating your profile', 'error')
        print(f"Error updating profile: {e}")
    
    return redirect(url_for('profile'))

def add_columns():
    conn = sqlite3.connect('database.db')
    cursor = conn.cursor()
    
    # Add new columns
    try:
        cursor.execute("ALTER TABLE users ADD COLUMN doctor_type TEXT DEFAULT NULL")
        cursor.execute("ALTER TABLE users ADD COLUMN years_worked INTEGER DEFAULT NULL")
        conn.commit()
        print("Columns added successfully")
    except Exception as e:
        print(f"Error: {e}")
    
    # Verify the columns were added
    cursor.execute("PRAGMA table_info(users)")
    columns = cursor.fetchall()
    print("\nCurrent table structure:")
    for column in columns:
        print(column)
    
    conn.close()

# Run the function
add_columns()

if __name__ == '__main__':
    app.run(debug=True)