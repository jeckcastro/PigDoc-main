import os
import numpy as np
import logging
from flask import Flask, request, jsonify, render_template
import tensorflow as tf
from PIL import Image
import cv2
from pathlib import Path

app = Flask(__name__)

# Load the TFLite model for disease detection
interpreter = tf.lite.Interpreter(model_path=r"detect.tflite")
interpreter.allocate_tensors()

# Get input and output tensors
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s:%(message)s')
logger = logging.getLogger('pigdoc')

# Log model input/output details at startup
try:
    logger.info('TFLite input_details: %s', input_details)
    logger.info('TFLite output_details: %s', output_details)
except Exception as e:
    logger.warning('Could not log model details: %s', e)

# Load COCO model for pig detection (via TensorFlow Hub)
try:
    pig_detector = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=True,
        weights='imagenet'
    )
except:
    pig_detector = None

# Define disease classes
DISEASE_CLASSES = [
    "Healthy",
    "Respiratory Disease",
    "Skin Disease",
    "Gastrointestinal Disease"
]

# ImageNet class IDs for pig-related animals
PIG_CLASS_IDS = [341, 342, 343, 344]  # Pig, hog, wild boar, piglet classes in ImageNet

def is_pig_image(image):
    """
    Validate if the image contains a pig using MobileNetV2.
    Returns True if pig is detected, False otherwise.
    """
    if pig_detector is None:
        return True  # If model not available, allow all images
    
    try:
        # Resize image for MobileNetV2
        img_resized = cv2.resize(image, (224, 224))
        img_array = np.expand_dims(img_resized.astype('float32') / 255.0, axis=0)
        
        # Get predictions
        predictions = pig_detector.predict(img_array, verbose=0)
        top_class = np.argmax(predictions[0])
        confidence = predictions[0][top_class]
        
        # Check if top prediction is pig-related (ImageNet class 341-344)
        # Class 341 is typically "pig, hog, wild boar"
        is_pig = top_class in PIG_CLASS_IDS or (top_class >= 341 and top_class <= 344)
        
        # Lower threshold - if confidence in pig detection is > 0.3
        return is_pig and confidence > 0.3
    except Exception as e:
        logger.warning('Error in pig detection: %s', e)
        return True  # On error, allow the image

def preprocess_image(image):
    # Resize and format image to match model input requirements
    input_shape = input_details[0]['shape']
    input_dtype = input_details[0]['dtype']

    # Determine layout (NHWC or NCHW) and target height/width
    # Typical TF Lite: [1, height, width, channels]
    needs_transpose = False
    if len(input_shape) == 4:
        # check if model uses NCHW (1, C, H, W)
        if input_shape[1] in (1, 3):
            # NCHW
            channels = int(input_shape[1])
            target_h = int(input_shape[2])
            target_w = int(input_shape[3])
            needs_transpose = True
        else:
            # NHWC
            target_h = int(input_shape[1])
            target_w = int(input_shape[2])
            channels = int(input_shape[3])
    else:
        # Fallback to common size
        target_h, target_w, channels = 224, 224, 3

    # cv2.resize expects (width, height)
    resized = cv2.resize(image, (target_w, target_h))

    # Ensure channel count
    if channels == 1 and resized.ndim == 3:
        resized = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
        resized = resized[:, :, np.newaxis]

    # Convert dtype according to model requirement
    if input_dtype == np.uint8:
        proc = resized.astype(np.uint8)
    else:
        proc = resized.astype(np.float32) / 255.0

    # If model expects NCHW, transpose HWC -> CHW
    if needs_transpose:
        proc = np.transpose(proc, (2, 0, 1))

    # Add batch dimension
    proc = np.expand_dims(proc, axis=0)
    return proc

def predict_disease(image):
    # Preprocess the image
    processed_image = preprocess_image(image)
    
    # Set input tensor
    interpreter.set_tensor(input_details[0]['index'], processed_image)
    
    # Run inference
    interpreter.invoke()

    # Collect all outputs (some TFLite models have multiple outputs, e.g., detection models)
    outputs = [interpreter.get_tensor(d['index']) for d in output_details]

    # Case A: simple classifier returning a vector matching DISEASE_CLASSES
    for out in outputs:
        if out.ndim == 2 and out.shape[1] == len(DISEASE_CLASSES):
            probs = out
            pred = int(np.argmax(probs[0]))
            confidence = float(probs[0][pred])
            disease_name = DISEASE_CLASSES[pred]
            # If model is confident (>50%), mark as Good
            if confidence > 0.5:
                status = "Good"
            else:
                status = "Healthy" if disease_name == "Healthy" else "Need to Cure"
            mapping = {
                'strategy': 'classifier',
                'raw_class_id': int(pred),
                'mapped_index': int(pred)
            }
            logger.info('Classifier mapping: %s, confidence=%.4f', mapping, confidence)
            return {
                'disease': disease_name,
                'confidence': confidence,
                'confidence_percentage': round(confidence * 100, 2),
                'status': status,
                'raw_outputs': [o.tolist() for o in outputs],
                'mapping': mapping
            }

    # Case B: detection-style model (boxes, classes, scores, num)
    boxes = None
    scores = None
    classes = None
    num = None
    for out in outputs:
        if out.ndim == 3 and out.shape[2] == 4:
            boxes = out
        elif out.ndim == 2 and out.shape[1] >= 1:
            maxv = float(np.max(out))
            if maxv <= 1.0:
                if scores is None:
                    scores = out
            else:
                if classes is None:
                    classes = out
        elif out.ndim == 1:
            num = out

    if scores is not None and classes is not None:
        top_idx = int(np.argmax(scores[0]))
        confidence = float(scores[0][top_idx])
        # class ids from detection models are often floats and 1-based
        raw_class_id = float(classes[0][top_idx])
        class_id = int(round(raw_class_id)) - 1
        if 0 <= class_id < len(DISEASE_CLASSES):
            disease_name = DISEASE_CLASSES[class_id]
        else:
            disease_name = f'class_{class_id+1}'
        # If model is confident (>50%), mark as Good
        if confidence > 0.5:
            status = "Good"
        else:
            status = "Healthy" if disease_name == "Healthy" else "Need to Cure"
        mapping = {
            'strategy': 'detection_1based_round_subtract1',
            'raw_class_id': float(raw_class_id),
            'mapped_index': int(class_id)
        }
        logger.info('Detection mapping: %s, confidence=%.4f', mapping, confidence)
        return {
            'disease': disease_name,
            'confidence': confidence,
            'confidence_percentage': round(confidence * 100, 2),
            'status': status,
            'raw_outputs': [o.tolist() for o in outputs],
            'mapping': mapping
        }

    # Fallback: try interpreting first output as vector
    try:
        out0 = outputs[0]
        if out0.ndim == 2:
            pred = int(np.argmax(out0[0]))
            confidence = float(out0[0][pred])
            disease_name = DISEASE_CLASSES[pred] if pred < len(DISEASE_CLASSES) else f'index_{pred}'
            if confidence > 0.5:
                status = "Good"
            else:
                status = "Healthy" if disease_name == "Healthy" else "Need to Cure"
            return {
                'disease': disease_name,
                'confidence': confidence,
                'confidence_percentage': round(confidence * 100, 2),
                'status': status,
                'raw_outputs': [o.tolist() for o in outputs]
            }
    except Exception:
        pass

    # If nothing matched, return raw outputs for inspection
    return {
        'disease': 'unknown',
        'confidence': 0.0,
        'confidence_percentage': 0.0,
        'status': 'Not Healthy',
        'raw_outputs': [o.tolist() for o in outputs]
    }


@app.route('/debug', methods=['GET'])
def debug_info():
    """Return model input/output metadata for debugging."""
    try:
        info = {
            'input_details': [{
                'name': d.get('name'),
                'shape': [int(x) for x in d.get('shape', [])],
                'dtype': str(d.get('dtype'))
            } for d in input_details],
            'output_details': [{
                'name': d.get('name'),
                'shape': [int(x) for x in d.get('shape', [])],
                'dtype': str(d.get('dtype'))
            } for d in output_details]
        }
        return jsonify({'success': True, 'debug': info})
    except Exception as e:
        logger.exception('Error building debug info')
        return jsonify({'success': False, 'error': str(e)}), 500


def _safe_sample_path(sample_path: str) -> Path:
    """Resolve and validate a sample path so it stays inside the project directory."""
    base = Path.cwd()
    candidate = (base / sample_path).resolve()
    if not str(candidate).startswith(str(base.resolve())):
        raise ValueError('sample_path is outside the project directory')
    return candidate


@app.route('/test_predict', methods=['POST'])
def test_predict():
    """Run a prediction for debugging. Accepts multipart file upload (`file`) OR a JSON/form `sample_path` relative to project root.

    Returns raw model output array, predicted index, confidence, and status.
    """
    try:
        # Prefer uploaded file
        if 'file' in request.files and request.files['file'].filename != '':
            file = request.files['file']
            img = Image.open(file.stream).convert('RGB')
            img_array = np.array(img)
        else:
            sample_path = request.form.get('sample_path') or request.args.get('sample_path')
            if not sample_path:
                return jsonify({'success': False, 'error': 'No file uploaded and no sample_path provided'}), 400
            safe_path = _safe_sample_path(sample_path)
            if not safe_path.exists():
                return jsonify({'success': False, 'error': f'sample_path not found: {safe_path}'}), 400
            img = Image.open(str(safe_path)).convert('RGB')
            img_array = np.array(img)

        # Log shapes for debugging
        logger.info('Running test prediction on image shape: %s', img_array.shape)

        # Use predict_disease to get consistent prediction logic and raw outputs
        result = predict_disease(img_array)
        result['success'] = True
        return jsonify(result)
    except Exception as e:
        logger.exception('Error in test_predict')
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/')
def home():
    return render_template('Homepage.html')

@app.route('/index')
def detection():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        # Read and convert image
        img = Image.open(file.stream).convert('RGB')
        img_array = np.array(img)
        
        # Validate if image contains a pig
        if not is_pig_image(img_array):
            return jsonify({
                'error': 'Image does not contain a pig. Please upload an image of a pig for disease detection.',
                'success': False
            }), 400
        
        # Get prediction
        result = predict_disease(img_array)
        result['success'] = True
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e), 'success': False}), 500

if __name__ == '__main__':
    app.run(debug=True) 