
from imutils import paths
import pickle
import cv2
import os
import numpy as np
from ultralytics import YOLO

# Grabbing the input images in our dataset
print("[INFO] quantifying faces with YOLOv8n...")
imagePaths = list(paths.list_images("dataset"))

# Load YOLOv8n model
model = YOLO("yolov8n.pt")

knownFaces = []
knownNames = []

for (i, imagePath) in enumerate(imagePaths):
	print(f"[INFO] processing image {i+1}/{len(imagePaths)}")
	name = imagePath.split(os.path.sep)[-2]
	image = cv2.imread(imagePath)
	results = model(image)
	boxes = results[0].boxes.xyxy.cpu().numpy() if len(results) > 0 else []
	for box in boxes:
		x1, y1, x2, y2 = map(int, box[:4])
		face_crop = image[y1:y2, x1:x2]
		if face_crop.size == 0:
			continue
		# Flatten the face crop as a simple encoding (for demo, not robust)
		encoding = cv2.resize(face_crop, (32, 32)).flatten()
		knownFaces.append(encoding)
		knownNames.append(name)

print("[INFO] Serializing encodings...")
data = {"encodings": knownFaces, "names": knownNames}
with open("encodings.pickle", "wb") as f:
	f.write(pickle.dumps(data))
