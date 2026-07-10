import sys
sys.dont_write_bytecode = True

import cv2
from object_detector import *
import numpy as np
import os

# Standard Credit/ID Card dimensions in cm
CARD_WIDTH_CM = 8.5

# Load Object Detector
detector = HomogeneousBgDetector()

# Define the image path here (change this to your image's name)
img_path = r"D:/object_size_main/test2.jpeg"

if not os.path.exists(img_path):
    print(f"Error: Could not find '{img_path}'. Please place an image with that name in this folder or update the img_path in the code.")
    sys.exit()

img = cv2.imread(img_path)

if img is None:
    print(f"Error: Could not load image from '{img_path}'.")
    sys.exit()

# Detect objects on the white background
contours = detector.detect_objects(img)

if len(contours) > 0:
    # Sort contours from left to right based on their x-coordinate.
    # This allows us to always reliably identify the card, 
    # as long as the user placed it on the LEFT side of the image.
    bounding_boxes = [cv2.boundingRect(c) for c in contours]
    (contours, bounding_boxes) = zip(*sorted(zip(contours, bounding_boxes), key=lambda b: b[1][0]))

    pixel_cm_ratio = None

    # Process each detected object
    for i, cnt in enumerate(contours):
        # Get the rotated bounding box
        rect = cv2.minAreaRect(cnt)
        (x, y), (w, h), angle = rect

        box = cv2.boxPoints(rect)
        box = np.int32(box)

        if i == 0:
            # ----------------------------------------------------
            # The first object (left-most) is the REFERENCE CARD
            # ----------------------------------------------------
            
            # We assume the longest side of the bounding box is the card's width (8.56cm)
            long_side_pixels = max(w, h)
            pixel_cm_ratio = long_side_pixels / CARD_WIDTH_CM
            
            # Draw the reference card in GREEN
            cv2.circle(img, (int(x), int(y)), 5, (0, 255, 0), -1)
            cv2.polylines(img, [box], True, (0, 255, 0), 3)
            cv2.putText(img, "ID Card (Reference)", (int(x - 80), int(y - 30)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
        else:
            # ----------------------------------------------------
            # The remaining objects are what we are MEASURING
            # ----------------------------------------------------
            if pixel_cm_ratio is not None:
                # Calculate real dimensions of the object
                object_width = w / pixel_cm_ratio
                object_height = h / pixel_cm_ratio

                # Draw measured objects in RED
                cv2.circle(img, (int(x), int(y)), 5, (0, 0, 255), -1)
                cv2.polylines(img, [box], True, (0, 0, 255), 2)
                cv2.putText(img, "W: {} cm".format(round(object_width, 1)), (int(x - 50), int(y - 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 150, 255), 2)
                cv2.putText(img, "H: {} cm".format(round(object_height, 1)), (int(x - 50), int(y + 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 150, 255), 2)

# Resize image for better viewing on screen if it's too large
height, width = img.shape[:2]
max_height = 800
max_width = 1200
if height > max_height or width > max_width:
    scaling_factor = min(max_height / height, max_width / width)
    img = cv2.resize(img, None, fx=scaling_factor, fy=scaling_factor, interpolation=cv2.INTER_AREA)

cv2.imshow("ID Card Scale Measurement", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
