import cv2
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh
cap = cv2.VideoCapture(0)

# Indices des points de MediaPipe autour des yeux
LEFT_EYE = [33, 133, 159, 145]   # oeil gauche
RIGHT_EYE = [362, 263, 386, 374] # oeil droit

with mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True) as face_mesh:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        if results.multi_face_landmarks:
            for landmarks in results.multi_face_landmarks:
                # Pour chaque œil, dessiner un rectangle
                for eye_indices in [LEFT_EYE, RIGHT_EYE]:
                    coords = [(int(landmarks.landmark[i].x * w),
                               int(landmarks.landmark[i].y * h)) for i in eye_indices]
                    x_min = min([x for x, y in coords])
                    y_min = min([y for x, y in coords])
                    x_max = max([x for x, y in coords])
                    y_max = max([y for x, y in coords])
                    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

        cv2.imshow("Eyes Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
