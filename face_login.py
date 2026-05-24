import hashlib
import os
import pickle
import tkinter as tk
from tkinter import messagebox

import cv2
import numpy as np

DATA_DIR = "face_data"
USERS_FILE = os.path.join(DATA_DIR, "users.pkl")
MODEL_FILE = os.path.join(DATA_DIR, "face_model.yml")
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def load_users() -> dict:
    if not os.path.exists(USERS_FILE):
        return {}
    with open(USERS_FILE, "rb") as f:
        return pickle.load(f)


def save_users(users: dict) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(USERS_FILE, "wb") as f:
        pickle.dump(users, f)


def create_recognizer():
    if not hasattr(cv2.face, "LBPHFaceRecognizer_create"):
        raise RuntimeError("opencv-contrib-python is required for face recognition")
    return cv2.face.LBPHFaceRecognizer_create()


def detect_face(gray_frame):
    cascade = cv2.CascadeClassifier(CASCADE_PATH)
    faces = cascade.detectMultiScale(gray_frame, scaleFactor=1.2, minNeighbors=5)
    if len(faces) == 0:
        return None
    x, y, w, h = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[0]
    return gray_frame[y : y + h, x : x + w], (x, y, w, h)


def capture_faces(username: str, target_count: int = 20) -> bool:
    os.makedirs(DATA_DIR, exist_ok=True)
    user_folder = os.path.join(DATA_DIR, username)
    os.makedirs(user_folder, exist_ok=True)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        messagebox.showerror("Camera error", "Could not open webcam.")
        return False

    count = len([name for name in os.listdir(user_folder) if name.endswith(".png")])
    messagebox.showinfo(
        "Capture faces",
        "Press 'q' to stop early. Please position your face clearly inside the camera view.",
    )

    while count < target_count:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face_data = detect_face(gray)
        if face_data is not None:
            face, (x, y, w, h) = face_data
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            file_path = os.path.join(user_folder, f"{username}_{count:03d}.png")
            cv2.imwrite(file_path, face)
            count += 1
            cv2.putText(frame, f"Captured {count}/{target_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Face Capture", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    if count == 0:
        messagebox.showwarning("Capture failed", "No face images were captured.")
        return False

    messagebox.showinfo("Capture complete", f"Captured {count} face images for '{username}'.")
    return True


def train_model() -> bool:
    if not os.path.exists(DATA_DIR):
        messagebox.showwarning("No data", "No face data directory found. Register a face first.")
        return False

    face_samples = []
    labels = []
    label_names = {}
    label_id = 0

    for username in sorted(os.listdir(DATA_DIR)):
        user_folder = os.path.join(DATA_DIR, username)
        if not os.path.isdir(user_folder):
            continue

        label_names[label_id] = username
        for filename in os.listdir(user_folder):
            if not filename.lower().endswith(".png"):
                continue
            path = os.path.join(user_folder, filename)
            image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            face_samples.append(image)
            labels.append(label_id)
        label_id += 1

    if len(face_samples) == 0:
        messagebox.showwarning("No faces", "No face images found for training.")
        return False

    recognizer = create_recognizer()
    recognizer.train(face_samples, np.array(labels))
    recognizer.write(MODEL_FILE)

    meta_path = os.path.join(DATA_DIR, "label_map.pkl")
    with open(meta_path, "wb") as f:
        pickle.dump(label_names, f)

    messagebox.showinfo("Training complete", f"Face recognition model trained with {label_id} users.")
    return True


def recognize_face():
    if not os.path.exists(MODEL_FILE):
        messagebox.showwarning("Model missing", "Train the face model before logging in with face recognition.")
        return None

    meta_path = os.path.join(DATA_DIR, "label_map.pkl")
    if not os.path.exists(meta_path):
        messagebox.showwarning("Label map missing", "Cannot find face label map. Re-train the model.")
        return None

    with open(meta_path, "rb") as f:
        label_map = pickle.load(f)

    recognizer = create_recognizer()
    recognizer.read(MODEL_FILE)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        messagebox.showerror("Camera error", "Could not open webcam.")
        return None

    found = None
    messagebox.showinfo("Face login", "Look at the camera clearly. Press 'q' to finish the scan.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face_data = detect_face(gray)
        if face_data is not None:
            face, (x, y, w, h) = face_data
            label_id, confidence = recognizer.predict(face)
            username = label_map.get(label_id, "unknown")
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"{username} ({confidence:.1f})", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            found = (username, confidence)

        cv2.imshow("Face Login", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    return found


class FaceLoginApp:
    def __init__(self, root):
        root.title("Face Login System")
        root.geometry("420x280")
        root.resizable(False, False)

        self.username_var = tk.StringVar()
        self.password_var = tk.StringVar()

        tk.Label(root, text="Username:").place(x=20, y=20)
        tk.Entry(root, textvariable=self.username_var, width=30).place(x=120, y=20)

        tk.Label(root, text="Password:").place(x=20, y=60)
        tk.Entry(root, textvariable=self.password_var, show="*", width=30).place(x=120, y=60)

        tk.Button(root, text="Register User", width=18, command=self.register_user).place(x=20, y=110)
        tk.Button(root, text="Capture Face Samples", width=18, command=self.capture_face).place(x=220, y=110)
        tk.Button(root, text="Train Face Model", width=18, command=self.train_face_model).place(x=20, y=160)
        tk.Button(root, text="Login with Password", width=18, command=self.login_with_password).place(x=220, y=160)
        tk.Button(root, text="Login with Face", width=18, command=self.login_with_face).place(x=120, y=210)

    def register_user(self):
        username = self.username_var.get().strip()
        password = self.password_var.get().strip()
        if not username or not password:
            messagebox.showwarning("Missing data", "Please enter both username and password.")
            return

        users = load_users()
        if username in users:
            messagebox.showwarning("Already exists", "That username already exists.")
            return

        users[username] = hash_password(password)
        save_users(users)
        messagebox.showinfo("Registered", f"User '{username}' was registered successfully.")

    def capture_face(self):
        username = self.username_var.get().strip()
        if not username:
            messagebox.showwarning("Missing username", "Enter the username to capture face samples.")
            return
        capture_faces(username)

    def train_face_model(self):
        train_model()

    def login_with_password(self):
        username = self.username_var.get().strip()
        password = self.password_var.get().strip()
        users = load_users()
        if username not in users:
            messagebox.showerror("Login failed", "Username not found.")
            return
        if users[username] != hash_password(password):
            messagebox.showerror("Login failed", "Incorrect password.")
            return
        messagebox.showinfo("Login success", f"Welcome, {username}! Password login succeeded.")

    def login_with_face(self):
        result = recognize_face()
        if result is None:
            return
        username, confidence = result
        if confidence < 70:
            messagebox.showinfo("Login success", f"Face recognized as '{username}' (confidence {confidence:.1f}).")
        else:
            messagebox.showwarning("Login failed", "Face not recognized with enough confidence.")


if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    root = tk.Tk()
    FaceLoginApp(root)
    root.mainloop()
