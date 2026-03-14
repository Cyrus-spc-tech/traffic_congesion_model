"""Smart traffic stop congestion detection and clearance time prediction."""
import argparse
import os
import sys

import cv2
import numpy as np

from congestion import CongestionAnalyzer
from detector import VehicleDetector
from sort import Sort


def parse_args():
	parser = argparse.ArgumentParser(
		description="Real-time traffic congestion detection and clearance time prediction"
	)
	parser.add_argument("--source", default="0", help="Video source: camera index or video path")
	parser.add_argument("--yolo-dir", default="yolo-coco", help="Directory with YOLOv3 files")
	parser.add_argument("--conf", type=float, default=0.5, help="Detector confidence threshold")
	parser.add_argument("--nms", type=float, default=0.3, help="NMS threshold")
	parser.add_argument("--max-age", type=int, default=5, help="SORT tracker max age")
	parser.add_argument("--min-hits", type=int, default=2, help="SORT tracker minimum hits")
	parser.add_argument("--queue-zone-height", type=int, default=220, help="Queue zone above stop line")
	parser.add_argument("--lanes", type=int, default=2, help="Number of lanes")
	parser.add_argument(
		"--manual-signal",
		action="store_true",
		help="Enable manual signal switching (press G or R)",
	)
	return parser.parse_args()


def open_capture(source_text):
	if source_text.isdigit():
		cap = cv2.VideoCapture(int(source_text))
	else:
		cap = cv2.VideoCapture(source_text)
	if not cap.isOpened():
		raise RuntimeError(f"Unable to open source: {source_text}")
	return cap


def draw_dashboard(frame, metrics, stop_line_y, queue_top_y, active_tracks):
	h, w = frame.shape[:2]
	panel_width = 360
	dashboard = np.zeros((h, panel_width, 3), dtype=np.uint8)
	dashboard[:] = (18, 18, 24)

	cv2.putText(dashboard, "Traffic Dashboard", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (65, 225, 255), 2)
	cv2.putText(dashboard, f"Signal: {metrics['signal']}", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 245, 255), 2)
	cv2.putText(dashboard, f"Tracked Vehicles: {active_tracks}", (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 2)
	cv2.putText(dashboard, f"Queue Count: {metrics['queue_count']}", (20, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 2)
	cv2.putText(dashboard, f"Queue Length: {metrics['queue_length_m']} m", (20, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 2)
	cv2.putText(dashboard, f"Flow Rate: {metrics['flow_rate']} veh/s", (20, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 2)
	cv2.putText(dashboard, f"Green Flow: {metrics['green_flow_rate']} veh/s", (20, 285), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 2)
	cv2.putText(dashboard, f"Clearance ETA: {metrics['clearance_time']} s", (20, 325), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (130, 255, 180), 2)

	signal_color = (0, 0, 255) if metrics["signal"] == "RED" else (0, 200, 0)
	cv2.circle(dashboard, (300, 80), 18, signal_color, -1)
	cv2.putText(dashboard, "R/G key", (260, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

	zone_h = max(1, stop_line_y - queue_top_y)
	zone_ratio = min(1.0, metrics["queue_count"] / max(1, active_tracks))
	bar_h = int(zone_h * zone_ratio)
	cv2.rectangle(dashboard, (280, h - zone_h - 30), (315, h - 30), (60, 60, 60), 2)
	cv2.rectangle(dashboard, (280, h - 30 - bar_h), (315, h - 30), (65, 225, 255), -1)
	cv2.putText(dashboard, "Queue", (252, h - zone_h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

	return np.hstack((frame, dashboard))


def main():
	args = parse_args()

	try:
		cap = open_capture(args.source)
	except RuntimeError as exc:
		print(str(exc))
		sys.exit(1)

	fps = cap.get(cv2.CAP_PROP_FPS)
	if fps <= 0:
		fps = 30.0

	ok, first_frame = cap.read()
	if not ok or first_frame is None:
		print("Unable to read initial frame from source")
		sys.exit(1)

	frame_h = first_frame.shape[0]
	stop_line_y = int(frame_h * 0.75)

	try:
		detector = VehicleDetector(args.yolo_dir, confidence=args.conf, threshold=args.nms)
	except Exception as exc:
		print(f"Detector initialization failed: {exc}")
		print(f"Expected YOLO files inside: {os.path.abspath(args.yolo_dir)}")
		sys.exit(1)

	tracker = Sort(max_age=args.max_age, min_hits=args.min_hits)
	analyzer = CongestionAnalyzer(
		stop_line_y=stop_line_y,
		queue_zone_height=args.queue_zone_height,
		fps=fps,
		lanes=args.lanes,
		auto_signal=not args.manual_signal,
	)

	cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

	print("Starting smart traffic monitor...")
	print("Controls: Q=quit | G=green | R=red (manual signal mode)")

	while True:
		ok, frame = cap.read()
		if not ok or frame is None:
			break

		detections = detector.detect(frame)
		if detections.size == 0:
			dets_for_sort = np.empty((0, 5))
		else:
			dets_for_sort = detections

		tracks = tracker.update(dets_for_sort)
		track_tuples = []
		for tr in tracks:
			x1, y1, x2, y2, tid = tr
			track_tuples.append((int(tid), float(x1), float(y1), float(x2), float(y2)))

		metrics = analyzer.update(track_tuples)

		cv2.line(frame, (0, analyzer.stop_line_y), (frame.shape[1], analyzer.stop_line_y), (0, 0, 255), 2)
		cv2.line(frame, (0, analyzer.queue_top_y), (frame.shape[1], analyzer.queue_top_y), (255, 170, 0), 1)
		cv2.putText(frame, "Queue Zone", (12, analyzer.queue_top_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 170, 0), 2)

		for tr in tracks:
			x1, y1, x2, y2, tid = tr
			x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
			color = (0, 200, 255)
			cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
			cv2.putText(frame, f"ID {int(tid)}", (x1, max(0, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

		output = draw_dashboard(
			frame=frame,
			metrics=metrics,
			stop_line_y=analyzer.stop_line_y,
			queue_top_y=analyzer.queue_top_y,
			active_tracks=len(tracks),
		)
		cv2.imshow("Smart Traffic Congestion System", output)

		key = cv2.waitKey(1) & 0xFF
		if key == ord("q"):
			break
		if args.manual_signal and key == ord("g"):
			analyzer.set_signal("GREEN")
		if args.manual_signal and key == ord("r"):
			analyzer.set_signal("RED")

	cap.release()
	cv2.destroyAllWindows()


if __name__ == "__main__":
	main()
