import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import time
import threading
from playsound import playsound


# ---------- CONFIG ----------
MODEL_PATH = r"C:/Users/rayha/PycharmProjects/Pythongit initProject2/eye_state_cnn_model.keras"
ALERT_SOUND = "alert.mp3"   # mettre le fichier .mp3 ou .wav dans le dossier du projet
INPUT_SIZE = (24, 24)       # taille attendue par ton modèle (adapter si différent)
CHANNELS = 1                # 1 si ton modèle attend grayscale, 3 si RGB
DROWSINESS_FRAMES = 20      # nombre de frames consécutifs fermés pour déclencher alerte
CONF_THRESHOLD = 0.5        # seuil de décision: prob > 0.5 => "Open" (adapter selon ton modèle)
# ----------------------------

# Charger ton modèle keras
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Modèle chargé :", MODEL_PATH)

# Mediapipe setup
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

# Indices landmarks (points utilises souvent pour eyes)
LEFT_EYE_IDX  = [33, 160, 158, 133, 153, 144]   # on utilise ces points pour définir bbox
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

cap = cv2.VideoCapture(0)

def play_alert():
    # jouer son dans un thread séparé pour ne pas bloquer la boucle
    threading.Thread(target=playsound, args=(ALERT_SOUND,), daemon=True).start()

def crop_eye_from_landmarks(landmarks, eye_indices, frame):
    """
    landmarks: list of mediapipe landmark (with x,y normalized)
    eye_indices: indices list for the eye
    frame: original BGR frame
    retourne la ROI eye (grayscale) et la bbox (x1,y1,x2,y2)
    """
    h, w, _ = frame.shape
    points = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in eye_indices]
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    # padding pour s'assurer qu'on prend toute l'oeil + petite marge
    pad_x = int(0.25 * (x_max - x_min))
    pad_y = int(0.35 * (y_max - y_min))

    x1 = max(0, x_min - pad_x)
    y1 = max(0, y_min - pad_y)
    x2 = min(w, x_max + pad_x)
    y2 = min(h, y_max + pad_y)

    eye_roi_color = frame[y1:y2, x1:x2]
    if eye_roi_color.size == 0:
        return None, (x1,y1,x2,y2)

    # conversion en gris si modèle attend grayscale
    eye_roi_gray = cv2.cvtColor(eye_roi_color, cv2.COLOR_BGR2GRAY) if CHANNELS == 1 else cv2.cvtColor(eye_roi_color, cv2.COLOR_BGR2RGB)
    return eye_roi_gray, (x1,y1,x2,y2)

def preprocess_eye(eye_img):
    """
    Prétraitement cohérent avec ton entraînement :
    - resize, normalize, reshape en batch
    """
    try:
        eye_resized = cv2.resize(eye_img, INPUT_SIZE)
    except Exception:
        return None
    if CHANNELS == 1:
        arr = eye_resized.reshape(1, INPUT_SIZE[0], INPUT_SIZE[1], 1).astype("float32") / 255.0
    else:
        arr = eye_resized.reshape(1, INPUT_SIZE[0], INPUT_SIZE[1], 3).astype("float32") / 255.0
    return arr

# paramètres pour la logique de somnolence
closed_frame_counter = 0
last_alert_time = 0
alert_cooldown = 5.0  # secondes entre deux alertes

with mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as face_mesh:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        eyes_detected = []  # stockera les prédictions pour chaque oeil

        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0].landmark

            # ---- LEFT EYE ----
            left_eye_roi, left_bbox = crop_eye_from_landmarks(face_landmarks, LEFT_EYE_IDX, frame)
            if left_eye_roi is not None:
                left_pre = preprocess_eye(left_eye_roi)
                if left_pre is not None:
                    pred = model.predict(left_pre)  # shape (1,1) ou (1,2) selon ton modèle
                    # Interprétation générique (adapter si ton modèle retourne logits/classes)
                    prob_open = float(pred[0][0])   # suppose que sortie [p_open]
                    state_left = "Open" if prob_open > CONF_THRESHOLD else "Closed"
                    eyes_detected.append(state_left)
                    # draw bbox + state text
                    x1,y1,x2,y2 = left_bbox
                    color = (0,255,0) if state_left=="Open" else (0,0,255)
                    cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                    cv2.putText(frame, f"L:{state_left} {prob_open:.2f}", (x1, y1-6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # ---- RIGHT EYE ----
            right_eye_roi, right_bbox = crop_eye_from_landmarks(face_landmarks, RIGHT_EYE_IDX, frame)
            if right_eye_roi is not None:
                right_pre = preprocess_eye(right_eye_roi)
                if right_pre is not None:
                    pred = model.predict(right_pre)
                    prob_open = float(pred[0][0])
                    state_right = "Open" if prob_open > CONF_THRESHOLD else "Closed"
                    eyes_detected.append(state_right)
                    x1,y1,x2,y2 = right_bbox
                    color = (0,255,0) if state_right=="Open" else (0,0,255)
                    cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                    cv2.putText(frame, f"R:{state_right} {prob_open:.2f}", (x1, y1-6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # ---- logique de drowsiness ----
        # On considère "yeux fermés" si au moins UN oeil prédit fermé (tu peux changer la logique)
        if len(eyes_detected) > 0:
            closed_now = all([s == "Closed" for s in eyes_detected])  # ou use any(...) selon préférence
        else:
            closed_now = False

        if closed_now:
            closed_frame_counter += 1
        else:
            closed_frame_counter = 0

        # si dépassé le seuil de frames -> alerte
        if closed_frame_counter >= DROWSINESS_FRAMES:
            # limiter fréquence alertes
            if time.time() - last_alert_time > alert_cooldown:
                last_alert_time = time.time()
                cv2.putText(frame, "DROWSINESS ALERT!", (40, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3)
                try:
                    play_alert()
                except Exception as e:
                    print("Erreur play alert:", e)

        # affichage
        cv2.imshow("Drowsiness (Mediapipe + ton_model)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
