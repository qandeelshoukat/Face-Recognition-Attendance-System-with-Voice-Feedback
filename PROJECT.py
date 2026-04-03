import cv2
import os
import numpy as np
import pandas as pd
from datetime import datetime
import pyttsx3
import threading
import time
from deepface import DeepFace

# ────────────────────────────────────────────────
# Text-to-Speech (non-blocking)
# ────────────────────────────────────────────────
engine = None
try:
    engine = pyttsx3.init('sapi5')
    engine.setProperty('rate', 150)
    engine.setProperty('volume', 1.0)
    voices = engine.getProperty('voices')
    for voice in voices:
        if "zira" in voice.name.lower():
            engine.setProperty('voice', voice.id)
            break
except Exception as e:
    print(f"[TTS INIT ERROR] {e}. Speech disabled.")

def speak(message):
    if engine is None:
        print(f"[TTS] {message}")
        return
    def _speak():
        try:
            engine.stop()
            engine.say(message)
            engine.runAndWait()
        except:
            pass
    threading.Thread(target=_speak, daemon=True).start()

# ────────────────────────────────────────────────
# Paths & Database
# ────────────────────────────────────────────────
data_dir = "registered_faces"
os.makedirs(data_dir, exist_ok=True)
attendance_file = "attendance.csv"

if not os.path.exists(attendance_file):
    pd.DataFrame(columns=["Name", "Timestamp"]).to_csv(attendance_file, index=False)

def mark_attendance(name):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pd.DataFrame([[name, ts]], columns=["Name", "Timestamp"]).to_csv(
        attendance_file, mode='a', header=False, index=False
    )
    print(f"✓ Attendance marked: {name}  {ts}")
    speak(f"Attendance marked for {name}")

# ────────────────────────────────────────────────
# Known faces cache (name → list of image paths)
# ────────────────────────────────────────────────
known_faces = {}

def load_known_faces():
    global known_faces
    known_faces.clear()
    for person in os.listdir(data_dir):
        d = os.path.join(data_dir, person)
        if not os.path.isdir(d): continue
        imgs = [os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(('.jpg','.png','.jpeg'))]
        if imgs:
            known_faces[person] = imgs
    print(f"[INFO] Loaded {len(known_faces)} persons")

load_known_faces()

# ────────────────────────────────────────────────
# Strict duplicate check (lower threshold = harder to match)
# ────────────────────────────────────────────────
def is_duplicate_face(probe_path, threshold=0.32):
    for name, paths in known_faces.items():
        for known_path in paths:
            try:
                res = DeepFace.verify(
                    probe_path, known_path,
                    model_name="SFace",
                    detector_backend="yunet",
                    distance_metric="cosine",
                    enforce_detection=False,
                    silent=True
                )
                if res.get("verified", False) and res.get("distance", 1.0) < threshold:
                    return name  # return conflicting name
            except:
                pass
    return None

# ────────────────────────────────────────────────
# Register with guided poses + live green outline + strict dup check
# ────────────────────────────────────────────────
def register_user(name):
    name = name.strip()
    if not name:
        print("Name cannot be empty")
        return

    user_dir = os.path.join(data_dir, name)
    os.makedirs(user_dir, exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Camera error")
        speak("Camera not working")
        return

    time.sleep(2.5)

    # Guided poses sequence
    poses = [
        ("Look straight at the camera", "straight"),
        ("Turn your head left (look left)", "left"),
        ("Turn your head right (look right)", "right"),
        ("Tilt your head up (look up)", "up"),
        ("Tilt your head down (look down)", "down")
    ]

    captured = 0
    MAX_IMAGES = len(poses)

    print(f"Registering {name} — follow the guided poses")
    speak(f"Registering {name}. We need 5 different head positions.")

    while captured < MAX_IMAGES:
        current_pose_text, _ = poses[captured]

        ret, frame = cap.read()
        if not ret:
            break

        display_frame = frame.copy()

        # Live green outline
        try:
            faces = DeepFace.extract_faces(
                display_frame,
                detector_backend="yunet",
                enforce_detection=False
            )
            if faces and len(faces) > 0:
                for face in faces:
                    area = face['facial_area']
                    x, y, w, h = area['x'], area['y'], area['w'], area['h']
                    cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(display_frame, "Face Detected", (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        except:
            pass

        # Show current pose instruction
        cv2.putText(display_frame, f"Pose {captured+1}/{MAX_IMAGES}: {current_pose_text}",
                    (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
        cv2.putText(display_frame, "Press 's' when ready    'q' to cancel",
                    (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

        cv2.imshow("Register - Follow the pose instructions", display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("Registration cancelled")
            speak("Registration cancelled")
            break

        if key == ord('s'):
            probe = "temp_probe_reg.jpg"
            cv2.imwrite(probe, frame)

            # Strict duplicate check before saving
            existing = is_duplicate_face(probe)
            if existing:
                print(f"✗ This face matches an existing user: {existing}")
                speak(f"This face is already registered under {existing}. Aborted.")
                if os.path.exists(probe):
                    os.remove(probe)
                cap.release()
                cv2.destroyAllWindows()
                return  # Stop entire registration

            # Save with thick green outline + pose label
            try:
                faces = DeepFace.extract_faces(probe, detector_backend="yunet", enforce_detection=False)
                if faces and len(faces) > 0:
                    area = faces[0]['facial_area']
                    x, y, w, h = area['x'], area['y'], area['w'], area['h']

                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 4)
                    cv2.putText(frame, f"SAVED - {current_pose_text.split('(')[0].strip()}",
                                (x + 10, y + h - 15), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)

                    save_path = os.path.join(user_dir, f"pose_{captured+1}.jpg")
                    cv2.imwrite(save_path, frame)
                    captured += 1
                    print(f"  Saved pose {captured}/{MAX_IMAGES}")
                    speak(f"Saved pose {captured}")
                else:
                    print("  No face detected — try again")
                    speak("No face detected — try again")
            except Exception as e:
                print(f"  Save error: {e}")
                speak("Issue saving — try again")

            time.sleep(1.5)
            if os.path.exists(probe):
                os.remove(probe)

    cap.release()
    cv2.destroyAllWindows()

    if captured >= 3:  # at least 3 good poses
        load_known_faces()
        print(f"✓ {name} registered successfully with {captured} different poses")
        speak(f"Registration complete for {name}")
    else:
        print("✗ Not enough poses captured (need at least 3)")
        speak("Not enough different positions. Please try registration again.")

# ────────────────────────────────────────────────
# Recognize & Mark Attendance (unchanged - responsive)
# ────────────────────────────────────────────────
def recognize_user():
    load_known_faces()
    if not known_faces:
        print("No registered users yet")
        speak("No one is registered. Register first.")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Camera error")
        speak("Camera not working")
        return

    time.sleep(2.5)
    print("Attendance mode – look at camera  (q = quit)")
    speak("Look at the camera for attendance")

    last_check = time.time() - 10
    temp_probe = "temp_probe_rec.jpg"
    recognized = False

    while not recognized:
        ret, frame = cap.read()
        if not ret: break

        cv2.imshow("Attendance - Press q to quit", frame)

        now = time.time()
        if now - last_check < 1.5:
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        last_check = now

        try:
            cv2.imwrite(temp_probe, frame)

            best_match = None
            best_dist = 999.0

            for person, paths in known_faces.items():
                for p in paths:  # now checks all poses per user
                    res = DeepFace.verify(
                        temp_probe, p,
                        model_name="SFace",
                        detector_backend="yunet",
                        distance_metric="cosine",
                        enforce_detection=False,
                        silent=True
                    )
                    if res.get("verified", False):
                        dist = res.get("distance", 1.0)
                        if dist < best_dist:
                            best_dist = dist
                            best_match = person

            if best_match and best_dist < 0.36:
                mark_attendance(best_match)
                recognized = True
                cv2.putText(frame, f"Welcome {best_match}", (50, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 100), 4)
                cv2.imshow("Attendance - Press q to quit", frame)
                time.sleep(3)
                break

        except:
            pass

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    if os.path.exists(temp_probe):
        os.remove(temp_probe)

    cap.release()
    cv2.destroyAllWindows()

    if not recognized:
        print("No match found")
        speak("Not recognized - try again")

# ────────────────────────────────────────────────
# Main Menu
# ────────────────────────────────────────────────
def main():
    while True:
        print("\n=== Face Attendance System ===")
        print("1   Register New User")
        print("2   Mark Attendance")
        print("0   Exit")
        choice = input("Enter choice: ").strip()

        if choice == "1":
            name = input("Enter name: ").strip()
            register_user(name)
        elif choice == "2":
            recognize_user()
        elif choice in ("0", "exit", "q"):
            print("Goodbye!")
            speak("Goodbye!")
            break
        else:
            print("Invalid choice")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nProgram stopped")
    finally:
        cv2.destroyAllWindows()