import cv2
import numpy as np
import tensorflow as tf
import time

# Load your trained model
model = tf.keras.models.load_model("C:/Users/rayha/PycharmProjects/PythonProject2/eye_state_cnn_model.keras")
print("✅ Modèle chargé avec succès !")

# Haar cascades
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

# Webcam
cap = cv2.VideoCapture(0)

# Drowsiness tracking
eye_closed_start = None
drowsiness_threshold = 2  # seconds

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    eyes_closed = False

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y + h, x:x + w]
        roi_color = frame[y:y + h, x:x + w]

        eyes = eye_cascade.detectMultiScale(roi_gray)
        for (ex, ey, ew, eh) in eyes:
            eye_img = roi_gray[ey:ey + eh, ex:ex + ew]
            eye_img = cv2.resize(eye_img, (24, 24))
            eye_img = eye_img.reshape(1, 24, 24, 1) / 255.0

            # Predict eye state
            prediction = model.predict(eye_img)
            state = "Open" if prediction[0][0] > 0.5 else "Closed"

            # Draw rectangle
            color = (0, 255, 0) if state == "Open" else (0, 0, 255)
            cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), color, 2)
            cv2.putText(roi_color, state, (ex, ey - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            if state == "Closed":
                eyes_closed = True

    # Drowsiness logic
    if eyes_closed:
        if eye_closed_start is None:
            eye_closed_start = time.time()
        elif time.time() - eye_closed_start >= drowsiness_threshold:
            cv2.putText(frame, "⚠ DROWSINESS ALERT ⚠", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
    else:
        eye_closed_start = None

    cv2.imshow("Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
