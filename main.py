import cv2
import numpy as np
import dlib
from imutils import face_utils
import pygame
import time
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# -----------------------------------------------
# INITIALIZE PYGAME ALERT SOUND
# -----------------------------------------------
pygame.mixer.init(frequency=44100, size=-16, channels=2)

def generate_beep(frequency=2500, duration_ms=800):
    sample_rate = 44100
    n_samples = int(sample_rate * duration_ms / 1000)
    t = np.linspace(0, duration_ms / 1000, n_samples, False)
    mono = (4096 * np.sin(2 * np.pi * frequency * t)).astype(np.int16)
    stereo = np.column_stack([mono, mono])
    sound = pygame.sndarray.make_sound(stereo)
    return sound

alert_sound = generate_beep()
last_alert_time = 0
ALERT_COOLDOWN = 3

def play_alert():
    global last_alert_time
    now = time.time()
    if now - last_alert_time > ALERT_COOLDOWN:
        alert_sound.play()
        last_alert_time = now

# -----------------------------------------------
# LOAD EMOTION CNN MODEL
# -----------------------------------------------
print("[1/3] Loading emotion model...")
emotion_model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(48,48,1)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(7, activation='softmax')
])
emotion_model.compile(optimizer='adam',
                      loss='categorical_crossentropy',
                      metrics=['accuracy'])
emotion_model.load_weights("emotion_model.keras")
print("   Emotion model loaded!")

EMOTION_LABELS = [
    "Angry", "Disgust", "Fear",
    "Happy", "Neutral", "Sad", "Surprise"
]
DANGEROUS_EMOTIONS = ["Angry", "Fear", "Disgust", "Sad"]

# -----------------------------------------------
# LOAD DLIB MODELS
# -----------------------------------------------
print("[2/3] Loading fatigue detector...")
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(
    "shape_predictor_68_face_landmarks.dat"
)
face_cascade = cv2.CascadeClassifier(
    "haarcascade_frontalface_default.xml"
)
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
(mStart, mEnd) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]
print("   Fatigue detector loaded!")

# -----------------------------------------------
# THRESHOLDS
# -----------------------------------------------
EAR_THRESHOLD = 0.25
EAR_CONSEC_FRAMES = 20
MAR_THRESHOLD = 0.60

# -----------------------------------------------
# HELPER FUNCTIONS
# -----------------------------------------------
def eye_aspect_ratio(eye):
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(mouth):
    A = np.linalg.norm(mouth[2] - mouth[10])
    B = np.linalg.norm(mouth[4] - mouth[8])
    C = np.linalg.norm(mouth[0] - mouth[6])
    return (A + B) / (2.0 * C)

def get_risk_level(drowsy, yawning, emotion):
    if drowsy and emotion in DANGEROUS_EMOTIONS:
        return "HIGH RISK", (0, 0, 255)
    elif drowsy or (yawning and emotion in DANGEROUS_EMOTIONS):
        return "MEDIUM RISK", (0, 165, 255)
    elif yawning or emotion in DANGEROUS_EMOTIONS:
        return "LOW RISK", (0, 255, 255)
    else:
        return "SAFE", (0, 255, 0)

# -----------------------------------------------
# COUNTERS
# -----------------------------------------------
eye_closed_counter = 0
is_drowsy = False
is_yawning = False
emotion = "Neutral"
confidence = 0.0

# -----------------------------------------------
# START WEBCAM
# -----------------------------------------------
print("[3/3] Starting webcam...")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Cannot access webcam.")
    exit()

print("\n==========================================")
print(" Driver Fatigue & Emotion Detection System")
print(" Press Q to quit")
print("==========================================\n")

# -----------------------------------------------
# MAIN LOOP
# -----------------------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # FATIGUE DETECTION
    faces_dlib = detector(gray, 0)
    is_drowsy = False
    is_yawning = False
    ear = 0.0
    mar = 0.0

    for face in faces_dlib:
        shape = predictor(gray, face)
        shape_np = face_utils.shape_to_np(shape)

        leftEye = shape_np[lStart:lEnd]
        rightEye = shape_np[rStart:rEnd]
        mouth = shape_np[mStart:mEnd]

        ear = (eye_aspect_ratio(leftEye) +
               eye_aspect_ratio(rightEye)) / 2.0
        mar = mouth_aspect_ratio(mouth)

        cv2.drawContours(frame,
            [cv2.convexHull(leftEye)], -1, (0, 255, 0), 1)
        cv2.drawContours(frame,
            [cv2.convexHull(rightEye)], -1, (0, 255, 0), 1)
        cv2.drawContours(frame,
            [cv2.convexHull(mouth)], -1, (0, 255, 0), 1)

        if ear < EAR_THRESHOLD:
            eye_closed_counter += 1
            if eye_closed_counter >= EAR_CONSEC_FRAMES:
                is_drowsy = True
        else:
            eye_closed_counter = 0

        if mar > MAR_THRESHOLD:
            is_yawning = True

    # EMOTION DETECTION
    faces_cv = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1,
        minNeighbors=5, minSize=(50, 50)
    )

    for (x, y, w, h) in faces_cv:
        face_roi = gray[y:y+h, x:x+w]
        face_roi = cv2.resize(face_roi, (48, 48))
        face_roi = face_roi.astype("float32") / 255.0
        face_roi = np.expand_dims(face_roi, axis=-1)
        face_roi = np.expand_dims(face_roi, axis=0)

        pred = emotion_model.predict(face_roi, verbose=0)
        emotion = EMOTION_LABELS[np.argmax(pred)]
        confidence = np.max(pred) * 100

    # RISK LEVEL
    risk_label, risk_color = get_risk_level(
        is_drowsy, is_yawning, emotion
    )

    if risk_label in ["MEDIUM RISK", "HIGH RISK"]:
        play_alert()

    # DRAW HUD
    h_frame, w_frame = frame.shape[:2]

    cv2.rectangle(frame, (0, 0), (w_frame, 90), (30, 30, 30), -1)

    cv2.putText(frame, "RISK: " + risk_label,
        (10, 35), cv2.FONT_HERSHEY_SIMPLEX,
        0.9, risk_color, 2)

    cv2.putText(frame,
        "Emotion: " + emotion + " (" + str(round(confidence, 1)) + "%)",
        (10, 70), cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (255, 255, 255), 2)

    cv2.putText(frame, "EAR: " + str(round(ear, 2)),
        (w_frame - 160, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65, (0, 255, 255), 2)

    cv2.putText(frame, "MAR: " + str(round(mar, 2)),
        (w_frame - 160, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65, (0, 255, 255), 2)

    y_alert = 120
    if is_drowsy:
        cv2.putText(frame, "!! DROWSINESS DETECTED !!",
            (10, y_alert),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 0, 255), 2)
        y_alert += 35

    if is_yawning:
        cv2.putText(frame, "!! YAWNING DETECTED !!",
            (10, y_alert),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 165, 255), 2)

    cv2.rectangle(frame,
        (0, h_frame - 40), (w_frame, h_frame),
        (30, 30, 30), -1)

    cv2.putText(frame,
        "Driver Fatigue & Emotion Monitoring  |  KIU Research 2026",
        (10, h_frame - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45, (180, 180, 180), 1)

    cv2.imshow(
        "Driver Fatigue & Emotion Detection - KIU Research",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# CLEANUP
cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()
print("System stopped.")