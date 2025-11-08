from flask import Flask, render_template, Response
import cv2
from ultralytics import YOLO
from playsound import playsound
import threading
import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage

app = Flask(__name__)

# Load YOLO model
model = YOLO("yolov8n.pt")

# ✅ Animal class labels
ANIMALS = [
    "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe"
]

# Paths
ALERT_SOUND = r"C:\Users\DRISHA\Desktop\animal alert system\static\alert.mp3"
CAPTURE_PATH = r"C:\Users\DRISHA\Desktop\animal alert system\static\detected.jpg"

# Your email credentials
SENDER_EMAIL = "shivanimon1907@gmail.com"
SENDER_PASSWORD = "pnnp tims rzgd vpnw"
RECEIVER_EMAIL = ["drishapmn1907@gmail.com", "8925339327@airtelmail.com"]

def play_alert_sound():
    if os.path.exists(ALERT_SOUND):
        threading.Thread(target=playsound, args=(ALERT_SOUND,), daemon=True).start()

# ✅ Send email alert with image attachment
def send_email_alert(detected_animals, image_path):
    try:
        subject = "🚨 Animal Detected on Highway"
        body = f"Alert! The system detected: {', '.join(detected_animals)}."

        msg = MIMEMultipart()
        msg["From"] = SENDER_EMAIL
        msg["To"] = ", ".join(RECEIVER_EMAIL)
        msg["Subject"] = subject

        msg.attach(MIMEText(body, "plain"))

        # Attach the image if it exists
        if os.path.exists(image_path):
            with open(image_path, "rb") as img_file:
                img_data = img_file.read()
                image = MIMEImage(img_data, name=os.path.basename(image_path))
                msg.attach(image)

        # Send email
        with smtplib.SMTP("smtp.gmail.com", 587) as server:
            server.starttls()
            server.login(SENDER_EMAIL, SENDER_PASSWORD)
            server.send_message(msg)

        print("📩 Email with image sent successfully!")
    except Exception as e:
        print("⚠️ Error sending email:", e)

# ✅ Process camera feed
def generate_frames():
    cap = cv2.VideoCapture(0)

    while True:
        success, frame = cap.read()
        if not success:
            break

        results = model(frame)
        detected_animals = []

        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]

            # Draw bounding boxes
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            color = (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            # ✅ If it's an animal, add to list
            if label in ANIMALS:
                detected_animals.append(label)

        # ✅ If animal detected → play sound + send email with image
        if detected_animals:
            # Save current frame
            cv2.imwrite(CAPTURE_PATH, frame)

            play_alert_sound()
            threading.Thread(
                target=send_email_alert,
                args=(detected_animals, CAPTURE_PATH),
                daemon=True
            ).start()

        # Stream video
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True)
