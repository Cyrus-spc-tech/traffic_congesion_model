"""YOLOv3 vehicle detector."""
import cv2
import numpy as np
import os

# Vehicle class IDs in COCO dataset
VEHICLE_CLASSES = {"car", "motorbike", "bus", "truck", "bicycle"}


class VehicleDetector:
    def __init__(self, yolo_dir: str, confidence: float = 0.5, threshold: float = 0.3):
        labels_path = os.path.join(yolo_dir, "coco.names")
        weights_path = os.path.join(yolo_dir, "yolov3.weights")
        config_path = os.path.join(yolo_dir, "yolov3.cfg")

        self.labels = open(labels_path).read().strip().split("\n")
        self.vehicle_ids = {i for i, l in enumerate(self.labels) if l in VEHICLE_CLASSES}
        self.confidence = confidence
        self.threshold = threshold

        self.net = cv2.dnn.readNetFromDarknet(config_path, weights_path)
        ln = self.net.getLayerNames()
        unconnected = self.net.getUnconnectedOutLayers()
        self.ln = [ln[int(i) - 1] for i in np.array(unconnected).flatten()]

    def detect(self, frame: np.ndarray):
        """Returns list of [x1, y1, x2, y2, score] for vehicles only."""
        H, W = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (416, 416), swapRB=True, crop=False)
        self.net.setInput(blob)
        outputs = self.net.forward(self.ln)

        boxes, confidences, class_ids = [], [], []
        for output in outputs:
            for det in output:
                scores = det[5:]
                cid = int(np.argmax(scores))
                conf = float(scores[cid])
                if conf > self.confidence and cid in self.vehicle_ids:
                    cx, cy, w, h = (det[0:4] * np.array([W, H, W, H])).astype(int)
                    x, y = cx - w // 2, cy - h // 2
                    boxes.append([x, y, w, h])
                    confidences.append(conf)
                    class_ids.append(cid)

        idxs = cv2.dnn.NMSBoxes(boxes, confidences, self.confidence, self.threshold)
        dets = []
        if len(idxs) > 0:
            for i in idxs.flatten():
                x, y, w, h = boxes[i]
                dets.append([x, y, x + w, y + h, confidences[i]])
        return np.array(dets, dtype=float) if dets else np.empty((0, 5))
