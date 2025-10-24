import cv2
import numpy as np
import time

# --- 1. Load the YOLO model ---
# You need to download these files: yolov3-tiny.cfg and yolov3-tiny.weights
# and coco.names (which contains the list of 80 objects this model can detect)
try:
    net = cv2.dnn.readNet("yolov3-tiny.weights", "yolov3-tiny.cfg")
    classes = []
    with open("coco.names", "r") as f:
        classes = [line.strip() for line in f.readlines()]
except cv2.error as e:
    print(f"Error loading model files: {e}")
    print("Please make sure 'yolov3-tiny.weights', 'yolov3-tiny.cfg', and 'coco.names' are in the same directory.")
    exit()

layer_names = net.getLayerNames()
try:
    # This logic handles potential differences in OpenCV versions
    output_layers_indices = net.getUnconnectedOutLayers()
    if isinstance(output_layers_indices[0], list) or isinstance(output_layers_indices[0], np.ndarray):
        output_layers = [layer_names[i[0] - 1] for i in output_layers_indices]
    else:
        output_layers = [layer_names[i - 1] for i in output_layers_indices]
except Exception as e:
    print(f"Error getting output layers: {e}")
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]


print("Model loaded successfully. Starting video processing...")

# --- 2. Open a video source ---
# Replace 'test_video.mp4' with the path to your video file
# or use 0 for your webcam: cap = cv2.VideoCapture(0)
try:
    cap = cv2.VideoCapture('test_video.mp4') 
    if not cap.isOpened():
        print("Error: Could not open video file.")
        exit()
except:
    print("Error: Video file not found. Make sure 'test_video.mp4' is in the same directory.")
    exit()

font = cv2.FONT_HERSHEY_PLAIN
colors = np.random.uniform(0, 255, size=(len(classes), 3))

while True:
    # --- 3. Read a frame from the video ---
    ret, frame = cap.read()
    if not ret:
        break  # End of video

    height, width, channels = frame.shape

    # --- 4. Pre-process the frame and run inference ---
    # Create a 'blob' from the image for the network
    blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)

    # --- 5. Process the detections ---
    class_ids = []
    confidences = []
    boxes = []

    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            
            # Filter weak detections and focus on relevant objects
            if confidence > 0.5 and (classes[class_id] == 'person' or classes[class_id] == 'car' or classes[class_id] == 'bicycle'):
                # Object detected
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)

                # Rectangle coordinates
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)

                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # Apply Non-Max Suppression (to remove duplicate boxes for the same object)
    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

    # --- 6. Draw results and make "decisions" ---
    if isinstance(indexes, np.ndarray):
        for i in indexes.flatten():
            x, y, w, h = boxes[i]
            label = str(classes[class_ids[i]])
            confidence = str(round(confidences[i], 2))
            color = colors[class_ids[i]]
            
            # Draw bounding box and label on the frame
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, label + " " + confidence, (x, y + 20), font, 2, color, 2)

            # --- SIMPLE EDGE LOGIC ---
            # If a person is detected and is large (close to the camera), print a warning.
            if label == 'person' and (w > 100 or h > 100):
                 print(f"WARNING: Person detected close by at ({x}, {y})")
                 # In a real car, this could trigger:
                 # publish_to_ros_topic('braking_controller/alert', 'PEDESTRIAN_NEAR')
                 
            if label == 'car' and (w > 200 or h > 200):
                 print(f"INFO: Vehicle detected nearby at ({x}, {y})")
                 # This could be fused with radar data.


    # --- 7. Display the result ---
    cv2.imshow("Image", frame)
    
    # Press 'q' to exit the loop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- 8. Cleanup ---
cap.release()
cv2.destroyAllWindows()
print("Processing finished.")