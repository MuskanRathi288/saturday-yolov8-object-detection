"""
YOLOv8 Object Detection on an Uploaded Image
---------------------------------------------
Run this in Google Colab. Each cell below is separated by a comment
banner so you can copy them into separate Colab cells if you prefer.
"""

# ============================================================
# Cell 1: Install YOLOv8 (Ultralytics)
# ============================================================
# !pip install ultralytics

# ============================================================
# Cell 2: Import Libraries
# ============================================================
from ultralytics import YOLO

try:
    from google.colab import files
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

from IPython.display import Image, display

# ============================================================
# Cell 3: Upload Image
# ============================================================
if IN_COLAB:
    uploaded = files.upload()
    image_path = list(uploaded.keys())[0]
else:
    # If running locally, place your image in this folder and
    # update the filename below.
    image_path = "sample.jpg"

# ============================================================
# Cell 4: Load YOLOv8 Model
# ============================================================
model = YOLO("yolov8n.pt")

# ============================================================
# Cell 5: Perform Object Detection
# ============================================================
results = model.predict(
    source=image_path,
    conf=0.25,
    save=True
)

print("Object Detection Completed Successfully!")

# ============================================================
# Cell 6: Display Output Image
# ============================================================
# YOLO saves results to runs/detect/predict/<original_filename>
output_path = f"runs/detect/predict/{image_path}"
display(Image(output_path))

# ============================================================
# Cell 7: Print Detected Objects
# ============================================================
print("\nDetected Objects:")
for box in results[0].boxes:
    class_id = int(box.cls[0])
    confidence = float(box.conf[0])
    object_name = model.names[class_id]
    print(f"{object_name} : {confidence:.2f}")
