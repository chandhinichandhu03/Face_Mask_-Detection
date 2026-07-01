import face_recognition
import cv2
import numpy as np
import json

def get_face_encodings(image_path):
    """
    Load an image and return the face encodings.
    """
    image = face_recognition.load_image_file(image_path)
    encodings = face_recognition.face_encodings(image)
    if len(encodings) > 0:
        return encodings[0].tolist()
    return None

def compare_faces(stored_encoding, current_encoding):
    """
    Compare a stored encoding with a current encoding from the webcam.
    """
    if stored_encoding is None or current_encoding is None:
        return False
    
    matches = face_recognition.compare_faces([np.array(stored_encoding)], np.array(current_encoding))
    return matches[0]

def get_encoding_from_frame(frame):
    """
    Extract face encoding from a single frame (OpenCV format).
    """
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    encodings = face_recognition.face_encodings(rgb_frame)
    if len(encodings) > 0:
        return encodings[0].tolist()
    return None
