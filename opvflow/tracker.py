#!/usr/bin/env python
"""
Sparse Lucas-Kanade tracking of the points detected by OPVFlow.

Each track is the trajectory of a point over the last `track_len` frames.
The signed speed is the distance travelled between the first and the last point
of the track, normalised by the frame height (as a %), positive when the motion
goes upwards.
"""

import cv2
import numpy as np

LK_PARAMS = dict(winSize=(15, 15),
                 maxLevel=2,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03))

TRACK_COLOR = (0, 255, 0)


class OpticalFlowTracker:
    def __init__(self, min_dist=60, track_len=15, max_tracks=50, lk_params=None):
        self.min_dist = min_dist
        self.track_len = track_len
        self.max_tracks = max_tracks
        self.lk_params = lk_params if lk_params is not None else LK_PARAMS

        self.tracks = []
        self.prev_gray = None

    def update(self, frame_bgr, draw=True):
        """
        Advance the existing tracks by one frame and return their speeds.

        Returns a list of (x, y, signed_speed), where (x, y) is the current
        position of the track.
        """
        height = frame_bgr.shape[0]
        frame_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        if self.tracks and self.prev_gray is not None:
            img0, img1 = self.prev_gray, frame_gray

            p0 = np.float32([tr[-1] for tr in self.tracks]).reshape(-1, 1, 2)
            p1, _, _ = cv2.calcOpticalFlowPyrLK(img0, img1, p0, None, **self.lk_params)
            p0r, _, _ = cv2.calcOpticalFlowPyrLK(img1, img0, p1, None, **self.lk_params)
            # forward-backward check: only points that track back survive
            d = abs(p0 - p0r).reshape(-1, 2).max(-1)
            good = d < 1

            new_tracks = []
            for tr, (x, y), good_flag in zip(self.tracks, p1.reshape(-1, 2), good):
                if not good_flag:
                    continue

                tr.append((x, y))
                if len(tr) > self.track_len:
                    del tr[0]

                if len(new_tracks) < self.max_tracks:
                    new_tracks.append(tr)
                    if draw:
                        cv2.circle(frame_bgr, (int(x), int(y)), 2, TRACK_COLOR, -1)

            self.tracks = new_tracks

            if draw:
                cv2.polylines(frame_bgr, [np.int32(tr) for tr in self.tracks],
                              False, TRACK_COLOR)

        velocities = []
        for tr in self.tracks:
            xi, yi = int(tr[0][0]), int(tr[0][1])
            xf, yf = int(tr[-1][0]), int(tr[-1][1])

            dist = int((np.linalg.norm(np.array([xf, yf]) - np.array([xi, yi])) / height) * 100)
            direction = 1.0 if (yi - yf) >= 1 else -1.0
            speed = dist * direction

            if draw:
                _draw_shadowed_text(frame_bgr, "{}".format(speed), (xi, yi))

            velocities.append((xf, yf, speed))

        self.prev_gray = frame_gray
        return velocities

    def add_point(self, point):
        """Start a new track at `point`, unless a track is already nearby."""
        for track in self.tracks:
            for p in track:
                if np.linalg.norm(np.array(point) - np.array(p)) < self.min_dist:
                    return False

        self.tracks.append([point])
        return True

    @staticmethod
    def nearest_speed(point, velocities):
        """Speed of the track closest to `point` (0.0 when there are no tracks)."""
        best_speed = 0.0
        min_dist = np.inf
        p1 = np.array(point, dtype=float)

        for xf, yf, speed in velocities:
            dist = np.linalg.norm(p1 - np.array([xf, yf], dtype=float))
            if dist < min_dist:
                min_dist = dist
                best_speed = speed

        return best_speed


def _draw_shadowed_text(img, text, org, scale=0.85):
    x, y = org
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_PLAIN, scale, (0, 255, 255), 1)
    cv2.putText(img, text, (x + 2, y + 2), cv2.FONT_HERSHEY_PLAIN, scale, (0, 0, 0), 1)
