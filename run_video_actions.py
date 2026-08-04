#!/usr/bin/env python
"""
OPV-Flow + temporal action classification on video.

OPVFlow detects oriented points, optical flow tracking estimates the speed of
each point, and the LSTM classifies the action over a sliding window of frames.

Usage:
    python run_video_actions.py --video video/test_cam.avi --output out/test_cam.avi
"""

import argparse
import os
import time

import cv2

from opvflow import (ActionClassifier, DEFAULT_VIDEO, LSTM_WEIGHTS, ModelOPVFlow,
                     OPVFLOW_WEIGHTS, OpticalFlowTracker)

ARROW_COLOR = (0, 255, 0)  # green (BGR)


def parse_args():
    parser = argparse.ArgumentParser(description="OPV-Flow actions - video inference")
    parser.add_argument('--video', type=str, default=DEFAULT_VIDEO,
                        help='video path (or webcam index, e.g. 0)')
    parser.add_argument('--output', type=str, default=None,
                        help='output .avi path (omit to skip recording)')
    parser.add_argument('--weights', type=str, default=OPVFLOW_WEIGHTS)
    parser.add_argument('--weights_lstm', type=str, default=LSTM_WEIGHTS)
    parser.add_argument('--conf', type=float, default=0.45, help='confidence threshold')
    parser.add_argument('--min_dist', type=int, default=60,
                        help='minimum distance (px) to start a new track')
    parser.add_argument('--fps', type=float, default=30.0, help='output video FPS')
    return parser.parse_args()


def draw_shadowed(img, text, org, scale=0.6):
    x, y = org
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 2)
    cv2.putText(img, text, (x + 2, y + 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2)


def open_writer(path, size, fps):
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    writer = cv2.VideoWriter(path, fourcc, fps, size)
    if not writer.isOpened():
        raise SystemExit(f"Failed to open output video: {path}")
    return writer


def main():
    args = parse_args()

    source = int(args.video) if args.video.isdigit() else args.video
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Failed to open video: {args.video}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = open_writer(args.output, (w, h), args.fps) if args.output else None

    model_opvflow = ModelOPVFlow(checkpoint_path=args.weights, conf_thresh=args.conf)
    model_actions = ActionClassifier(checkpoint_path=args.weights_lstm)
    tracker = OpticalFlowTracker(min_dist=args.min_dist)

    while True:
        start_time = time.time()

        ret, frame = cap.read()
        if not ret:
            break

        velocities = tracker.update(frame)

        # Deterministic order, to match the ordering used at training time
        points = sorted(model_opvflow.predict(frame),
                        key=lambda p: (p['point'][0], p['point'][1]))

        frame_features = []
        for point in points:
            x, y = point['point']
            ang_deg = point['angle_deg']

            model_opvflow._draw_oriented_arrow(frame, (x, y), ang_deg,
                                               color=ARROW_COLOR, thickness=2, tip=0.25)
            tracker.add_point((x, y))

            speed = tracker.nearest_speed((x, y), velocities)
            frame_features.append([x, y, ang_deg, speed])

        model_actions.push(frame_features)
        pred_activity, prob_activity = model_actions.predict()

        draw_shadowed(frame, f"Class: {pred_activity}", (10, 45))
        draw_shadowed(frame, f"Probability: {prob_activity:.0f}", (10, 70))

        fps = 1.0 / max(1e-6, (time.time() - start_time))
        draw_shadowed(frame, f"FPS: {fps:.0f}", (10, 20))

        cv2.imshow('OPV Flow - Actions', frame)
        if writer is not None:
            writer.write(frame)
        if (cv2.waitKey(1) & 0xFF) == ord('q'):
            break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
