import cv2 
from tensorflow.python.keras.models import model_from_json
import numpy as np

# Load the model
json_file = open("facialemotionmodel.json", "r")
model_json = json_file.read()
json_file.close()
model = model_from_json(model_json)
model.load_weights("facialemotionmodel.h5")

# Load Haar cascade
haar_file = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(haar_file)

# Function to extract features
def extract_features(image):
    feature = np.expand_dims(image, axis=-1)  # Add channel dimension
    feature = np.expand_dims(feature, axis=0) # Add batch dimension
    return feature / 255.0

# Start webcam
webcam = cv2.VideoCapture(0)  # Try 0 for the primary webcam
if not webcam.isOpened():
    print("Error: Could not access the webcam.")
    exit()

labels = {0: 'angry', 1: 'disgust', 2: 'fear', 3: 'happy', 4: 'neutral', 5: 'sad', 6: 'surprise'}

while True:
    ret, im = webcam.read()
    if not ret:
        print("Error: Failed to capture image.")
        break
    
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        print("No faces detected.")
    
    for (p, q, r, s) in faces:
        # Extract and preprocess the face
        image = gray[q:q+s, p:p+r]
        if image.size == 0:
            continue
        image = cv2.resize(image, (48, 48))
        img = extract_features(image)
        
        # Predict emotion
        pred = model.predict(img)
        prediction_label = labels[pred.argmax()]
        
        # Draw rectangle and label
        cv2.rectangle(im, (p, q), (p + r, q + s), (255, 0, 0), 2)
        cv2.putText(im, '%s' % (prediction_label), 
                    (max(p - 10, 0), max(q - 10, 0)), 
                    cv2.FONT_HERSHEY_COMPLEX_SMALL, 
                    2, (0, 0, 255))
    
    # Show the result
    cv2.imshow("Output", im)
    
    # Exit on 'q' key press
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

# Release resources and close windows
webcam.release()
cv2.destroyAllWindows()
