#!/usr/bin/env python3
"""Convert fight footage into the dataset's 16-joint 3D skeleton format (one person per video).

    pip install mediapipe opencv-python
    # download once: https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task
    python video_to_skeleton.py clip.mp4 clip.npz --model pose_landmarker_heavy.task

Output .npz: joints (T,16,3) metres, y-up, hip-centred (MediaPipe world landmarks carry no global translation,
so root trajectory is NOT available for real video), valid (T,) bool, fps.
Labels (action, onset) are not produced: annotate real clips by hand or with a model pretrained on the
synthetic data. Run fightdata.canonicalize() on both real and synthetic skeletons so they share one frame.
"""
import argparse
import cv2
import numpy as np
import mediapipe as mp

# MediaPipe pose landmark indices
LM = dict(l_ear=7, r_ear=8, l_sh=11, r_sh=12, l_el=13, r_el=14, l_wr=15, r_wr=16,
          l_hip=23, r_hip=24, l_kn=25, r_kn=26, l_an=27, r_an=28)


def to16(lm):
    """(33,3) MediaPipe world landmarks -> (16,3) in the dataset joint order, y-up right-handed."""
    p = lambda n: lm[LM[n]]
    pel = (p("l_hip") + p("r_hip")) / 2
    neck = (p("l_sh") + p("r_sh")) / 2
    head = (p("l_ear") + p("r_ear")) / 2
    j = np.stack([pel, (pel + neck) / 2, neck, head,
                  p("l_sh"), p("l_el"), p("l_wr"), p("r_sh"), p("r_el"), p("r_wr"),
                  p("l_hip"), p("l_kn"), p("l_an"), p("r_hip"), p("r_kn"), p("r_an")])
    return j * np.array([1, -1, -1])          # image y-down / z-away -> y-up (proper rotation about x)


def convert(path, model, target_fps=30):
    vision = mp.tasks.vision
    opts = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model),
        running_mode=vision.RunningMode.VIDEO, num_poses=1)
    cap = cv2.VideoCapture(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or target_fps
    joints, valid, acc, n_src = [], [], 0.0, 0
    with vision.PoseLandmarker.create_from_options(opts) as lmk:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts = int(1000 * n_src / src_fps)
            n_src += 1
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            res = lmk.detect_for_video(img, ts)           # run on every source frame to keep tracking stable
            acc += target_fps / src_fps                   # then resample to target_fps (skip/duplicate frames)
            while acc >= 1.0:
                acc -= 1.0
                if res.pose_world_landmarks:
                    lm = np.array([[l.x, l.y, l.z] for l in res.pose_world_landmarks[0]])
                    joints.append(to16(lm)); valid.append(True)
                else:
                    joints.append(joints[-1] if joints else np.zeros((16, 3))); valid.append(False)
    cap.release()
    return np.array(joints, np.float32), np.array(valid), target_fps


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("out")
    ap.add_argument("--model", default="pose_landmarker_heavy.task")
    ap.add_argument("--fps", type=int, default=30)
    a = ap.parse_args()
    j, v, fps = convert(a.video, a.model, a.fps)
    np.savez_compressed(a.out, joints=j, valid=v, fps=fps)
    print(f"{len(j)} frames, {v.mean():.0%} with a detected person -> {a.out}")
