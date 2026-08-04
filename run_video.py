#!/usr/bin/env python
"""
OPV-Flow detection on video: oriented arrows from OPVFlow + optical flow tracking.

Usage:
    python run_video.py --video video/test_cam.avi
"""

import argparse
import time

import cv2

from opvflow import DEFAULT_VIDEO, ModelOPVFlow, OPVFLOW_WEIGHTS, OpticalFlowTracker

ARROW_COLOR = (0, 158, 115)  # green (BGR)


def parse_args():
    parser = argparse.ArgumentParser(description="OPV-Flow - video inference")
    parser.add_argument('--video', type=str, default=DEFAULT_VIDEO,
                        help='video path (or webcam index, e.g. 0)')
    parser.add_argument('--weights', type=str, default=OPVFLOW_WEIGHTS)
    parser.add_argument('--conf', type=float, default=0.45, help='confidence threshold')
    parser.add_argument('--min_dist', type=int, default=30,
                        help='minimum distance (px) to start a new track')
    parser.add_argument('--delay', type=int, default=15, help='per-frame wait in ms')
    return parser.parse_args()


def main():
    args = parse_args()

    source = int(args.video) if args.video.isdigit() else args.video
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Failed to open video: {args.video}")

    model = ModelOPVFlow(checkpoint_path=args.weights, conf_thresh=args.conf)
    tracker = OpticalFlowTracker(min_dist=args.min_dist)

    while True:
        t0 = time.time()
        ok, frame = cap.read()
        if not ok:
            break

        tracker.update(frame)

        for out in model.predict(frame):
            x, y = out['point']
            model._draw_oriented_arrow(frame, (x, y), out['angle_deg'],
                                       color=ARROW_COLOR, thickness=2, tip=0.25)
            tracker.add_point((x, y))

        fps = 1.0 / max(1e-6, (time.time() - t0))
        cv2.putText(frame, f'FPS: {fps:.2f}', (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)

        cv2.imshow("OPV Flow", frame)
        if (cv2.waitKey(args.delay) & 0xFF) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
