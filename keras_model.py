from keras.models import load_model  # TensorFlow is required for Keras to work
import cv2  # Install opencv-python
import numpy as np

# Disable scientific notation for clarity
np.set_printoptions(suppress=True)

# === Load the model ===
model_path = "keras_model.h5"  # Use full path if needed
try:
    model = load_model(model_path, compile=False)
    print("✅ Model loaded successfully.")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit(1)

# === Load the labels ===
try:
    with open("labels.txt", "r") as file:
        class_names = [line.strip() for line in file.readlines()]
except FileNotFoundError:
    print("❌ labels.txt not found.")
    exit(1)

# === Initialize webcam ===
camera = cv2.VideoCapture(0)
if not camera.isOpened():
    print("❌ Could not open webcam.")
    exit(1)

print("🎥 Press ESC to exit.")

while True:
    ret, frame = camera.read()
    if not ret:
        print("⚠️ Failed to grab frame.")
        break

    # Resize to 224x224
    image = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)

    # Show image
    cv2.imshow("Webcam Image", image)

    # Preprocess for model
    image_array = np.asarray(image, dtype=np.float32).reshape(1, 224, 224, 3)
    image_array = (image_array / 127.5) - 1  # Normalize to [-1, 1]

    # Predict
    prediction = model.predict(image_array, verbose=0)
    index = np.argmax(prediction)
    class_name = class_names[index]
    confidence_score = prediction[0][index]

    # Output
    print(f"🔎 Class: {class_name} | Confidence: {confidence_score * 100:.2f}%")

    # Exit on ESC
    if cv2.waitKey(1) == 27:
        print("👋 Exiting...")
        break

# Cleanup
camera.release()
cv2.destroyAllWindows()
