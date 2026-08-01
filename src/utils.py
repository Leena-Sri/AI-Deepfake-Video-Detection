import cv2
from mtcnn import MTCNN
import numpy as np

def detect_and_crop_face(frame, detector):
    """Detect and crop face from a frame using MTCNN."""
    results = detector.detect_faces(frame)
    if results:
        x, y, w, h = results[0]['box']
        face = frame[y:y+h, x:x+w]
        face = cv2.resize(face, (224, 224))  # Resize to model input
        return face
    return None

def extract_frames(video_path, num_frames=10):
    """Extract evenly spaced frames from a video."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total_frames // num_frames)
    for i in range(0, total_frames, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if ret:
            frames.append(frame)
        if len(frames) >= num_frames:
            break
    cap.release()
    return frames