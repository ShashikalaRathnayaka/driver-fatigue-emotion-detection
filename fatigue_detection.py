import cv2
import numpy as np
import dlib
from imutils import face_utils
import pygame
import time

# -------------------------------
# INITIALIZE ALERT SOUND
# -------------------------------
pygame.mixer.init()

def play_alert():
    frequency = 2500
    duration = 1000
    pygame.mixer.Sound(pygame.sndarray.make_sound(
        np.array([4096 * np.sin(2 * np.pi * frequency * 
        np.arange(44100 * duration // 1000) / 44100)],
        dtype=np.int16).reshape(-1)
    )).play()

# -------------------------------
# EYE ASPECT RATIO (EAR)
# Measures how open the eye is
# If EAR < threshold = eye closed
# -------------------------------
def eye_aspect_ratio(eye):
    # Vertical distances
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    # Horizontal distance
    C = np.linalg.norm(eye[0] - eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

# -------------------------------
# MOUTH ASPECT RATIO (MAR)
# Measures how open the mouth is
# If MAR > threshold = yawning
# -------------------------------
def mouth_aspect_ratio(mouth):
    A = np.linalg.norm(mouth[2] - mouth[10])
    B = np.linalg.norm(mouth[4] - mouth[8])
    C = np.linalg.norm(mouth[0] - mouth[6])
    mar = (A + B) / (2.0 * C)
    return mar

# -------------------------------
# THRESHOLDS
# -------------------------------
EAR_THRESHOLD = 0.25      # Below this = eye closed
EAR_CONSEC_FRAMES = 20    # Frames eye must be closed to trigger alert
MAR_THRESHOLD = 0.6       # Above this = yawning

# -------------------------------
# COUNTERS
# -------------------------------
eye_closed_counter = 0
yawn_counter = 0
alert_displayed = False

# -------------------------------
# LOAD DLIB MODELS
# -------------------------------
print("Loading face detector...")
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(
    "shape_predictor_68_face_landmarks.dat"
)

# Facial landmark indexes
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
(mStart, mEnd) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]

# -------------------------------
# START WEBCAM
# -------------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Cannot access webcam.")
    exit()

print("===================================")
print("Real-Time Fatigue Detection Started")
print("Press Q to quit")
print("===================================")

# -------------------------------
# MAIN LOOP
# -------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray, 0)

    # Default status
    fatigue_status = "Alert"
    status_color = (0, 255, 0)  # Green

    for face in faces:
        # Get facial landmarks
        shape = predictor(gray, face)
        shape = face_utils.shape_to_np(shape)

        # Get eye coordinates
        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]

        # Get mouth coordinates
        mouth = shape[mStart:mEnd]

        # Calculate EAR for both eyes
        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)
        ear = (leftEAR + rightEAR) / 2.0

        # Calculate MAR for mouth
        mar = mouth_aspect_ratio(mouth)

        # Draw eye contours
        leftEyeHull = cv2.convexHull(leftEye)
        rightEyeHull = cv2.convexHull(rightEye)
        cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)

        # Draw mouth contour
        mouthHull = cv2.convexHull(mouth)
        cv2.drawContours(frame, [mouthHull], -1, (0, 255, 0), 1)

        # -------------------------------
        # FATIGUE DETECTION LOGIC
        # -------------------------------

        # Check eye closure
        if ear < EAR_THRESHOLD:
            eye_closed_counter += 1
            if eye_closed_counter >= EAR_CONSEC_FRAMES:
                fatigue_status = "DROWSY! WAKE UP!"
                status_color = (0, 0, 255)  # Red
                # Show alert on screen
                cv2.putText(frame, "DROWSINESS ALERT!",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 0, 255), 2)
        else:
            eye_closed_counter = 0

        # Check yawning
        if mar > MAR_THRESHOLD:
            yawn_counter += 1
            fatigue_status = "YAWNING DETECTED!"
            status_color = (0, 165, 255)  # Orange
            cv2.putText(frame, "YAWNING ALERT!",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 165, 255), 2)
        else:
            yawn_counter = 0

        # Display EAR and MAR values
        cv2.putText(frame, f"EAR: {ear:.2f}",
            (frame.shape[1]-150, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 255, 0), 2)
        cv2.putText(frame, f"MAR: {mar:.2f}",
            (frame.shape[1]-150, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 255, 0), 2)

        # Draw face rectangle
        (x, y, w, h) = face_utils.rect_to_bb(face)
        cv2.rectangle(frame, (x, y),
            (x+w, y+h), status_color, 2)

    # Display fatigue status at bottom
    cv2.putText(frame,
        f"Status: {fatigue_status}",
        (10, frame.shape[0]-20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7, status_color, 2)

    # Show frame
    cv2.imshow("Real-Time Driver Fatigue Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()
print("Fatigue detection stopped.")