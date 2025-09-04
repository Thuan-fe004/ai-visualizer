# multi_task/multi_task_model_v3.py
from datetime import datetime, timezone
import os
import pickle
import collections

# suppress some logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import cv2
import torch
import torch.nn.functional as F
import numpy as np
import tensorflow as tf
from ultralytics import YOLO

# disable eager for compatibility with your facenet code
tf.compat.v1.disable_eager_execution()

from deep_sort_realtime.deepsort_tracker import DeepSort
from multi_task import face_people_detect, face_recognition, config
from multi_task.HumanActionRecognition.src.lstm import ActionClassificationLSTM, WINDOW_SIZE
from multi_task.HumanActionRecognition.src.utils import draw_keypoints

# ---------------- Utilities ----------------

def draw_box_with_label(img, x1, y1, x2, y2, label, color=(0,255,0), y_offset=15):
    cv2.rectangle(img, (x1,y1), (x2,y2), color, 2)
    text_pos = (x1, max(0, y1 - y_offset))
    cv2.putText(img, label, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

def compute_iou(boxA, boxB):
    # boxes are (x1,y1,x2,y2)
    xA = max(boxA[0], boxB[0]); yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]); yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA); interH = max(0, yB - yA)
    inter = interW * interH
    areaA = max(0, (boxA[2]-boxA[0])) * max(0, (boxA[3]-boxA[1]))
    areaB = max(0, (boxB[2]-boxB[0])) * max(0, (boxB[3]-boxB[1]))
    denom = areaA + areaB - inter + 1e-6
    return inter / denom if denom > 0 else 0.0

def extract_pose_keypoints(frame, pose_detector, mp_to_coco_map):
    if frame is None or frame.size == 0:
        return None
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose_detector.process(rgb)
    if not results.pose_landmarks:
        return None
    h, w = frame.shape[:2]
    keypoints = []
    for idx in mp_to_coco_map:
        kp = results.pose_landmarks.landmark[idx]
        x = min(max(int(kp.x * w), 0), w-1)
        y = min(max(int(kp.y * h), 0), h-1)
        keypoints.append([x, y, kp.z])
    return torch.tensor(keypoints, dtype=torch.float32)

def predict_action(lstm, buffer_window, features, device, LABELS):
    if len(buffer_window) < WINDOW_SIZE:
        buffer_window.append(features)
        return None
    arr = torch.tensor(buffer_window, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = lstm(arr)
        probs = F.softmax(logits, dim=1)
        idx = probs.argmax(dim=1).item()
    buffer_window.pop(0)
    buffer_window.append(features)
    return LABELS.get(idx, 'NoAction')

def process_faces(face_imgs, model_face_id, class_face_id):
    """
    Reuse your existing face_recognition.compare_faces wrapper.
    face_imgs: list of BGR face crops
    returns: list of res_list per face (maybe [] if failed)
    """
    results = []
    for img in face_imgs:
        try:
            if img is None or img.size == 0:
                results.append([])
                continue
            res_list = face_recognition.compare_faces(img, model_face_id, class_face_id)
            results.append(res_list)
        except Exception:
            results.append([])
    return results

# ---------------- Core ----------------

# Simple fallback track when no DeepSORT available
class _SimpleTrack:
    def __init__(self, l, t, r, b, track_id):
        self._ltrb = (l,t,r,b)
        self.track_id = track_id
    def is_confirmed(self):
        return True
    def to_ltrb(self):
        return self._ltrb

def multy_task_model(img,
                     model_face_person,
                     model_face_id,
                     class_face_id,
                     pose_detector,
                     lstm_classifier,
                     LABELS,
                     mp_to_coco_map,
                     buffer_windows_dict,
                     device,
                     tracker: DeepSort,
                     track_name_store: dict,
                     run_faceid_emotionid=True,
                     run_action=True,
                     detection_conf=0.45,
                     iou_match_threshold=0.35,
                     frame_count=0,
                     face_rec_interval=10,
                     clear_tracks_when_no_persons=True):
    """
    Returns:
      img (annotated),
      name_f_e_list (names per face detection in this frame),
      face_boxes (detections),
      name_action_list (per tracked person),
      person_boxes_out (tracked boxes),
      person_infos (list of dict)
    """

    h, w = img.shape[:2]

    # --- 1) Detect: separate person detections and face detections
    detections = face_people_detect.predict_face_people(model_face_person, img, detection_conf)
    face_boxes = []
    face_confs = []
    person_detections_for_tracker = []  # for DeepSort: [ [x,y,w,h], conf, cls ]
    # If model marks 'person' and also face as separate labels
    for det in detections:
        for box in det.boxes:
            cls = int(box.cls[0])
            label = det.names[cls].lower()
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w-1, x2), min(h-1, y2)
            if x2 <= x1 or y2 <= y1:
                continue

            if label in ['face', 'person_face', 'facebox']:
                face_boxes.append((x1, y1, x2, y2))
                face_confs.append(conf)
            elif label == 'person':
                person_detections_for_tracker.append([[x1, y1, x2-x1, y2-y1], conf, cls])
            else:
                # unknown label -> ignore
                pass

    # --- 2) Update tracker only with person detections
    tracks = []
    try:
        if tracker is not None:
            if len(person_detections_for_tracker) == 0 and clear_tracks_when_no_persons:
                # clear tracks if you don't want stale boxes when no persons detected
                try:
                    # deep_sort_realtime keeps tracks internally; simplest safe approach:
                    # (there's no official public API to clear, so we try reset by recreating)
                    # But we don't want to recreate every frame — so only clear by marking tracks empty
                    # Use attribute if exists:
                    if hasattr(tracker, "tracks"):
                        tracker.tracks = []
                except Exception:
                    pass
                tracks = []
            else:
                tracks = tracker.update_tracks(person_detections_for_tracker, frame=img)
        else:
            # fallback: create simple tracks from person detections
            simple_tracks = []
            next_id = 1
            for det in person_detections_for_tracker:
                xywh = det[0]
                l = int(xywh[0]); t = int(xywh[1]); r = int(xywh[0] + xywh[2]); b = int(xywh[1] + xywh[3])
                simple_tracks.append(_SimpleTrack(l,t,r,b,next_id))
                next_id += 1
            tracks = simple_tracks
    except Exception:
        # fallback: simple tracks from person detections
        simple_tracks = []
        next_id = 1
        for det in person_detections_for_tracker:
            xywh = det[0]
            l = int(xywh[0]); t = int(xywh[1]); r = int(xywh[0] + xywh[2]); b = int(xywh[1] + xywh[3])
            simple_tracks.append(_SimpleTrack(l,t,r,b,next_id))
            next_id += 1
        tracks = simple_tracks

    # --- 3) Face recognition (only run every face_rec_interval frames) ---
    name_f_e_list = []
    face_results_raw = []
    if run_faceid_emotionid and face_boxes:
        run_recog = (face_rec_interval and face_rec_interval > 0 and frame_count % face_rec_interval == 0)
        if run_recog:
            crops = []
            for (x1,y1,x2,y2) in face_boxes:
                if x2 > x1 and y2 > y1:
                    crops.append(img[y1:y2, x1:x2])
                else:
                    crops.append(None)
            face_results_raw = process_faces(crops, model_face_id, class_face_id)
            for r in face_results_raw:
                if r and len(r) > 0:
                    name_f_e_list.append(r[0][0])
                else:
                    name_f_e_list.append("Unknown")
        else:
            face_results_raw = [[] for _ in face_boxes]
            name_f_e_list = ["Unknown"] * len(face_boxes)
    else:
        face_results_raw = [[] for _ in face_boxes]
        name_f_e_list = ["Unknown"] * len(face_boxes)

    # --- 4) For each track, match nearest face (by IoU) and predict action ---
    person_infos = []
    name_action_list = []
    person_boxes_out = []

    for track in tracks:
        try:
            confirmed = track.is_confirmed() if hasattr(track, "is_confirmed") else True
        except Exception:
            confirmed = True
        if not confirmed:
            continue

        # extract ltrb
        try:
            l,t,r,b = map(int, track.to_ltrb())
        except Exception:
            try:
                l,t,r,b = map(int, getattr(track, "to_ltrb")())
            except Exception:
                continue

        track_box = (max(0,l), max(0,t), min(w-1,r), min(h-1,b))
        track_id = getattr(track, "track_id", None)
        if track_id is None:
            track_id = id(track) & 0xFFFFFF

        # match face detection by IoU
        best_idx, best_iou = -1, 0.0
        for idx, fbox in enumerate(face_boxes):
            iou = compute_iou(track_box, fbox)
            if iou > best_iou:
                best_iou, best_idx = iou, idx

        # determine assigned name (only meaningful when recognition ran)
        assigned_name = "Unknown"
        assigned_prob = 0.0
        if best_idx >= 0 and face_results_raw and best_idx < len(face_results_raw):
            res_list = face_results_raw[best_idx]
            if res_list and len(res_list) > 0:
                assigned_name, assigned_prob = res_list[0][0], res_list[0][1]
                if assigned_prob < config.IOU_FACE_ID:
                    assigned_name = "Unknown"

        # track_name_store voting
        if track_id not in track_name_store:
            track_name_store[track_id] = {"counter": collections.Counter(), "last": "Unknown", "last_time": None}
        store = track_name_store[track_id]
        if face_rec_interval and face_rec_interval > 0 and frame_count % face_rec_interval == 0:
            store["counter"][assigned_name] += 1
            store["last_time"] = datetime.now(timezone.utc)

        # pick current name (prefer non-Unknown)
        most_common = store["counter"].most_common()
        current_name = "Unknown"
        if most_common:
            cand_name, cnt = most_common[0]
            if cand_name == "Unknown":
                for nm,c2 in most_common:
                    if nm != "Unknown":
                        current_name = nm
                        break
                else:
                    current_name = "Unknown"
            else:
                current_name = cand_name

        # action recognition using mediapipe keypoints + LSTM buffer for this track
        action_label = "NoAction"
        if run_action:
            x1,y1,x2,y2 = track_box
            if x2 > x1 and y2 > y1:
                crop = img[y1:y2, x1:x2]
                kpts = extract_pose_keypoints(crop, pose_detector, mp_to_coco_map)
                if kpts is not None:
                    # draw keypoints on crop (so skeleton appears on frame)
                    try:
                        draw_keypoints(kpts.cpu().numpy(), crop)
                    except Exception:
                        pass
                    feats = kpts[:, :2].flatten().tolist()
                    if track_id not in buffer_windows_dict:
                        buffer_windows_dict[track_id] = []
                    act = predict_action(lstm_classifier, buffer_windows_dict[track_id], feats, device, LABELS)
                    if act:
                        action_label = act

        # gather results
        person_infos.append({
            "track_id": track_id,
            "person_box": track_box,
            "name": current_name,
            "face_box": (face_boxes[best_idx] if best_idx >= 0 and best_idx < len(face_boxes) else None),
            "action": action_label,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "matched_detection_idx": best_idx,
            "matched_detection_iou": best_iou
        })
        name_action_list.append(action_label)
        person_boxes_out.append(track_box)

    # --- 5) Draw boxes: person boxes (blue) and face boxes (green).
    # Draw persons first (so face boxes are on top)
    for p in person_infos:
        x1,y1,x2,y2 = p["person_box"]
        # blue color for person (BGR)
        draw_box_with_label(img, x1, y1, x2, y2, f"ID {p['track_id']} | {p['name']} - {p['action']}", (255, 100, 0))

    # Draw face box for each matched face (green). Avoid duplicate overlay by checking matched idxs.
    matched_face_idxs = set()
    for p in person_infos:
        mi = p.get("matched_detection_idx")
        if isinstance(mi, int) and mi >= 0:
            matched_face_idxs.add(mi)
            fx1, fy1, fx2, fy2 = p["face_box"] if p["face_box"] else (None, None, None, None)
            if fx1 is not None:
                cv2.rectangle(img, (fx1, fy1), (fx2, fy2), (0, 200, 0), 2)

    # Draw remaining face detections (not matched to any person)
    for idx, fbox in enumerate(face_boxes):
        if idx in matched_face_idxs:
            continue
        fx1,fy1,fx2,fy2 = fbox
        label = name_f_e_list[idx] if idx < len(name_f_e_list) else "Face"
        draw_box_with_label(img, fx1, fy1, fx2, fy2, f"Face:{label}", (0,200,0))

    return img, name_f_e_list, face_boxes, name_action_list, person_boxes_out, person_infos

# ---------------- Load models helper ----------------

def load_models():
    """
    Load YOLO face+person model, FaceID model, LSTM action model.
    """
    device_str = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f"✅ Using device: {device_str}")

    model_face_person = YOLO(config.YOLO_FACE_PERSON_MODEL).to(device_str)

    # your FaceID pickle (classifier + class_names)
    with open(config.FACEID_AIRC_MODEL, 'rb') as f:
        model_face_id, class_face_id = pickle.load(f)

    device = torch.device(device_str)

    lstm_classifier = ActionClassificationLSTM.load_from_checkpoint(
        config.MODEL_ACTION, map_location=device)
    lstm_classifier.to(device).eval()

    return model_face_person, model_face_id, class_face_id, lstm_classifier, device

# ---------------- Test pipeline ----------------
def main():
    # Load models
    model_face_person, model_face_id, class_face_id, lstm_classifier, device = load_models()
    LABELS = config.LABELS_ACTION

    # Pose detector (MediaPipe)
    pose_detector = mp.solutions.pose.Pose(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    mp_to_coco_map = config.MP_TO_COCO_MAP
    buffer_windows_dict = {}
    tracker = DeepSort(max_age=30)   # bạn có thể config thêm cho tracker
    track_name_store = {}

    # Open camera
    cap = cv2.VideoCapture(config.URL_CAM)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"❌ Cannot open video source: {config.URL_CAM}")

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run multi-task model
        out, name_f_e_list, face_boxes, name_action_list, person_boxes, person_infos = multy_task_model(
            frame,
            model_face_person,
            model_face_id,
            class_face_id,
            pose_detector,
            lstm_classifier,
            LABELS,
            mp_to_coco_map,
            buffer_windows_dict,
            device,
            tracker,
            track_name_store,
            frame_count=frame_count
        )

        cv2.imshow('MultiTask Test', out)
        frame_count += 1

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()

