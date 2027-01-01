#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline MineVLA top-down RGB trajectory overlay. No CARLA, model or GPU required.

Reads the existing per-route inference_config.json, rgb_topdown/ and predictions/.
Uses CARLA ego coordinates (x forward, y right, z up) and the actual recorded
camera extrinsics. The network predicts XY only: z=TRAJECTORY_Z_M is an
explicit ego-local plane approximation, not a reconstructed 3D road surface.
"""
from pathlib import Path
import json
import math

import cv2
import numpy as np

from minevla_experiments import EXPERIMENTS, selected_experiment

# ================================ CONFIG =================================
# Either a single route's recording folder (contains rgb_topdown/, predictions/ and
# inference_config.json), or the parent directory of one/multiple recordings.
# None: automatically select evaluation root using config.yaml. Set a Path for a specific route.
INPUT_ROOT = None
OUTPUT_ROOT = Path('/media/kemove/8T/ll/2/outputs/minevla_closed_loop')
OUTPUT_FOLDER = 'rgb_topdown_with_trajectories'
OUTPUT_EXT = '.png'  # lossless new RGB images; '.jpg' is also supported
OVERWRITE = True    # only overwrites generated overlays, never original RGB
MAX_FRAMES = None   # per route; None = all recorded RGB frames

DRAW_PATH = True
DRAW_WAYPOINTS = True
# Solid circles only, no lines, no text or legend. OpenCV BGR order.
PATH_COLOR = (0, 255, 0)     # green
WAYPOINT_COLOR = (0, 0, 255) # red
PATH_RADIUS = 6
WAYPOINT_RADIUS = 4  # smaller red dot leaves a green rim if points coincide
TRAJECTORY_Z_M = 0.0  # metres relative to current ego origin; XY predictions
NEAR_PLANE_M = 0.1   # camera-forward depth; do not project behind the camera
# ==========================================================================


def read_json(path):
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)


def carla_rotation(roll, pitch, yaw):
    """CARLA Transform.get_matrix() rotation: local -> parent, degrees.

    Matches CARLA's Rotation convention, including pitch/roll signs.
    Do not use a generic right-handed Euler formula for CARLA transforms.
    """
    r, p, y = np.deg2rad([roll, pitch, yaw])
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    return np.array([
        [cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr],
        [cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr],
        [sp, -cp * sr, cp * cr],
    ], dtype=np.float64)


class Camera:
    def __init__(self, config):
        # Fail if metadata is absent rather than silently assuming old sedan pose.
        self.position = np.asarray(config['topdown_camera_pose_xyz_m'], dtype=np.float64)
        self.rpy = np.asarray(config['topdown_camera_rotation_deg'], dtype=np.float64)
        size = config['topdown_camera_size_wh']
        self.width, self.height = map(int, size)
        self.fov = float(config['topdown_camera_fov_deg'])
        if (self.position.shape != (3,) or self.rpy.shape != (3,) or
                not np.isfinite(self.position).all() or not np.isfinite(self.rpy).all() or
                self.width <= 0 or self.height <= 0 or not 0 < self.fov < 180):
            raise ValueError('Invalid camera metadata: pose, rotation, size or FOV')
        self.rotation = carla_rotation(*self.rpy)
        # CARLA camera FOV is horizontal. Square pixels; no image crop.
        self.focal = self.width / (2.0 * math.tan(math.radians(self.fov) / 2.0))
        self.center = np.array([self.width / 2.0, self.height / 2.0])

    def ego_xy_to_camera(self, xy, z):
        xyz = np.column_stack((xy, np.full(len(xy), z, dtype=np.float64)))
        # In column-vector form: R^T (P_ego - t). Here points are rows.
        return (xyz - self.position) @ self.rotation

    def project(self, cam_xyz):
        # CARLA camera x forward, y right, z up -> pinhole x right, y down,
        # z forward. cam_xyz must already be in front of the near plane.
        return self.focal * np.array([cam_xyz[1], -cam_xyz[2]]) / cam_xyz[0] + self.center

    def project_point(self, xyz):
        if xyz[0] < NEAR_PLANE_M:
            return None
        uv = self.project(xyz)
        if not np.isfinite(uv).all():
            return None
        u, v = uv
        if not (0 <= u <= self.width - 1 and 0 <= v <= self.height - 1):
            return None
        return tuple(np.rint(uv).astype(int))

def draw_trajectory(img, camera, xy, color, radius):
    points = camera.ego_xy_to_camera(xy, TRAJECTORY_Z_M)
    visible = [p for p in (camera.project_point(q) for q in points) if p is not None]
    for p in visible:
        cv2.circle(img, p, radius, color, -1, cv2.LINE_AA)
    return len(visible)


def trajectory(data, key, expected):
    value = np.asarray(data[key], dtype=np.float64)
    if value.shape != (expected, 2) or not np.isfinite(value).all():
        raise ValueError('{} must be finite with shape ({}, 2), got {}'.format(key, expected, value.shape))
    return value


def route_dirs(root):
    if not root.is_dir():
        raise FileNotFoundError('INPUT_ROOT does not exist: {}'.format(root))
    files = ([root/'inference_config.json'] if (root/'inference_config.json').is_file()
             else sorted(root.rglob('inference_config.json')))
    return [p.parent for p in files if (p.parent/'rgb_topdown').is_dir() and (p.parent/'predictions').is_dir()]


def process_route(route):
    camera = Camera(read_json(route/'inference_config.json'))
    rgb_dir, pred_dir = route/'rgb_topdown', route/'predictions'
    output = route/OUTPUT_FOLDER
    # Never overwrite any existing raw-data directory, even via symlink.
    protected = [route] + [route / name for name in ('rgb','rgb_topdown','predictions',
        'lidar_bev','lidar_bev_png','language','measurements','boxes','lidar_raw')]
    if output.resolve() in tuple(p.resolve() for p in protected):
        raise ValueError('OUTPUT_FOLDER must be separate from the input folders')
    output.mkdir(exist_ok=True)
    images = sorted((p for p in rgb_dir.iterdir() if p.is_file() and p.stem.isdigit()
                     and p.suffix.lower() in ('.jpg','.jpeg','.png')), key=lambda p: int(p.stem))
    if len({p.stem for p in images}) != len(images):
        raise ValueError('Duplicate top-down RGB frame names: {}'.format(rgb_dir))
    if MAX_FRAMES is not None:
        images = images[:MAX_FRAMES]
    counts = dict(saved=0, existing=0, missing_prediction=0, invalid=0,
                  no_visible_path=0, no_visible_waypoints=0)
    print('\n[ROUTE] {}'.format(route), flush=True)
    print('[CAMERA] xyz={} rpy={} size={}x{} hfov={} deg'.format(
        camera.position.tolist(),camera.rpy.tolist(),camera.width,camera.height,camera.fov), flush=True)
    for i, rgb_path in enumerate(images, 1):
        pred_path = pred_dir/(rgb_path.stem+'.json')
        if not pred_path.is_file():
            counts['missing_prediction'] += 1
            continue  # never pair a prediction from a different time
        out = output/(rgb_path.stem+OUTPUT_EXT)
        if out.exists() and not OVERWRITE:
            counts['existing'] += 1
            continue
        if out.resolve() == rgb_path.resolve():
            raise ValueError('Refusing to overwrite the original RGB')
        try:
            data = read_json(pred_path)
            if int(data['frame_id']) != int(rgb_path.stem):
                raise ValueError('Prediction frame_id does not match RGB filename')
            if data.get('coordinate_system') != 'ego x forward, y right, metres':
                raise ValueError('Unexpected prediction coordinate system: {!r}'.format(data.get('coordinate_system')))
            path = trajectory(data, 'path', 20)
            wps = trajectory(data, 'speed_waypoints', 10)
            # imdecode/encode works with non-ASCII file paths as well.
            image = cv2.imdecode(np.fromfile(str(rgb_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (camera.height, camera.width):
                raise ValueError('Top-down RGB dimensions do not match recorded camera metadata')
            if DRAW_PATH:
                n = draw_trajectory(image, camera, path, PATH_COLOR, PATH_RADIUS)
                if not n:
                    counts['no_visible_path'] += 1
            if DRAW_WAYPOINTS:
                n = draw_trajectory(image, camera, wps, WAYPOINT_COLOR, WAYPOINT_RADIUS)
                if not n:
                    counts['no_visible_waypoints'] += 1
            options = ([cv2.IMWRITE_PNG_COMPRESSION, 3] if OUTPUT_EXT == '.png'
                       else [cv2.IMWRITE_JPEG_QUALITY, 98])
            ok, encoded = cv2.imencode(OUTPUT_EXT, image, options)
            if not ok:
                raise RuntimeError('Image encoding failed')
            encoded.tofile(str(out))
            counts['saved'] += 1
        except (ValueError, KeyError, TypeError, OSError, RuntimeError, cv2.error) as exc:
            counts['invalid'] += 1
            print('[WARNING] {}: {}'.format(rgb_path.name, exc), flush=True)
        if i % 100 == 0:
            print('[PROGRESS] {}/{} top-down RGB frames'.format(i, len(images)), flush=True)
    print('[SUMMARY] RGB={} {} output={}'.format(len(images), counts, output), flush=True)
    return counts


def main():
    if (OUTPUT_EXT not in ('.png', '.jpg') or NEAR_PLANE_M <= 0 or not np.isfinite(TRAJECTORY_Z_M)
            or PATH_RADIUS <= 0 or WAYPOINT_RADIUS <= 0):
        raise ValueError('Invalid output format or projection settings')
    if MAX_FRAMES is not None and MAX_FRAMES <= 0:
        raise ValueError('MAX_FRAMES must be positive or None')
    if not OUTPUT_FOLDER or Path(OUTPUT_FOLDER).name != OUTPUT_FOLDER or OUTPUT_FOLDER in ('.','..','rgb','rgb_topdown','predictions','lidar_bev','lidar_bev_png','language','measurements','boxes','lidar_raw'):
        raise ValueError('Choose a separate output directory name')
    root = Path(INPUT_ROOT) if INPUT_ROOT is not None else OUTPUT_ROOT / EXPERIMENTS[selected_experiment()][2]
    routes = route_dirs(root.expanduser().resolve())
    if not routes:
        raise RuntimeError('No recording containing inference_config.json, rgb_topdown/ and predictions/ found. Re-run closed-loop evaluation with SAVE_TOPDOWN_RGB=True; old recordings cannot provide the missing view.')
    totals = {}
    for route in routes:
        for k, v in process_route(route).items():
            totals[k] = totals.get(k, 0) + v
    print('\n[DONE] routes={} {}'.format(len(routes), totals), flush=True)
    if totals.get('invalid', 0) or totals.get('missing_prediction', 0):
        print('[WARNING] Some RGB frames could not be paired or rendered; inspect the messages above.', flush=True)
    if not totals.get('saved', 0) and not totals.get('existing', 0):
        raise RuntimeError('No trajectory overlays were saved')


if __name__ == '__main__':
    main()
