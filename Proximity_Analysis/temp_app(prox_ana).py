import streamlit as st
import cv2
import numpy as np
import tempfile
import time
from deep_sort_realtime.deepsort_tracker import DeepSort
from itertools import combinations
import math
from typing import List, Tuple

st.set_page_config(layout="wide")
st.title("CCTV Video Analytics — Detection, Dwell & Proximity Analysis")

with st.sidebar:
    st.header("Settings")
    model_choice = st.selectbox('Choose YOLO Model', ['YOLOv4', 'YOLOv4-tiny'])
    uploaded_file = st.file_uploader('Upload a video file (.mp4, .avi, .mov)', type=['mp4', 'avi', 'mov'])
    analytics_option = st.multiselect(
        "Enable Analyses (you can choose multiple):",
        ["Heatmap", "Dwell analysis", "Person detection", "People proximity", "Person-to-zone", "Person-to-object"],
        default=["People proximity"]
    )
    st.markdown("---")
    st.write("### Proximity thresholds (meters)")
    people_threshold_m = st.number_input("People-to-people threshold (meters)", value=1.0, min_value=0.1, step=0.1)
    zone_threshold_m = st.number_input("Person-to-zone threshold (meters)", value=0.5, min_value=0.0, step=0.1)
    object_threshold_m = st.number_input("Person-to-object threshold (meters)", value=0.8, min_value=0.1, step=0.1)

    st.markdown("---")
    st.write("### Calibration")
    st.write("If you want real-world distances, enter pixels per meter (px/m).")
    pixels_per_meter = st.number_input("Pixels per meter (leave 0 for pixel-units)", min_value=0.0, value=0.0, step=1.0)

    st.markdown("---")
    st.write("### Zone (x1, y1, x2, y2)")
    zone_input = st.text_input("Zone coords (comma-separated)", value="100,200,400,600")
    try:
        ZONE = tuple(map(int, zone_input.split(",")))
        if len(ZONE) != 4:
            raise ValueError()
    except Exception:
        st.warning("Invalid zone format. Using default (100,200,400,600)")
        ZONE = (100, 200, 400, 600)

    st.markdown("---")
    st.write("### Object classes to check (COCO indices or names)")
    st.write("Examples: 'person' is 0. For person-to-object choose object classes like 'bicycle,car' or '1,2'.")
    object_classes_input = st.text_input("Comma-separated classes or indices", value="car,bicycle")
    st.markdown("---")
    confidence_thresh = st.slider("Detection confidence threshold", 0.0, 1.0, 0.5)


if model_choice == 'YOLOv4':
    weights_path = 'models/yolov4.weights'
    config_path = 'models/yolov4.cfg'
    input_size = (416, 416)
else:
    weights_path = 'models/yolov4-tiny.weights'
    config_path = 'models/yolov4-tiny.cfg'
    input_size = (320, 320)

COCO_NAMES = [
    "person","bicycle","car","motorbike","aeroplane","bus","train","truck","boat","traffic light",
    "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
    "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
    "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard",
    "tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich",
    "orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","sofa","pottedplant","bed",
    "diningtable","toilet","tvmonitor","laptop","mouse","remote","keyboard","cell phone","microwave",
    "oven","toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"
]

def parse_object_classes(inp: str):
    inp = inp.strip()
    if not inp:
        return []
    parts = [p.strip() for p in inp.split(",")]
    out_idxs = []
    for p in parts:
        if p.isdigit():
            idx = int(p)
            if 0 <= idx < len(COCO_NAMES):
                out_idxs.append(idx)
        else:
            if p.lower() in [n.lower() for n in COCO_NAMES]:
                for i, n in enumerate(COCO_NAMES):
                    if n.lower() == p.lower():
                        out_idxs.append(i)
                        break
    return list(set(out_idxs))

OBJECT_CLASS_IDX = parse_object_classes(object_classes_input)


@st.cache_resource(show_spinner=False)
def load_network(weights: str, config: str):
    net = cv2.dnn.readNet(weights, config)
    layer_names = net.getLayerNames()
    try:
        out_layer_idxs = net.getUnconnectedOutLayers().flatten()
        output_layers = [layer_names[i - 1] for i in out_layer_idxs]
    except Exception:
        output_layers = [layer_names[i[0] - 1] for i in net.getUnconnectedOutLayers()]
    return net, output_layers

def pixel_distance(a: Tuple[int,int], b: Tuple[int,int]) -> float:
    return math.hypot(a[0]-b[0], a[1]-b[1])

def px_to_m(px: float) -> float:
    if pixels_per_meter and pixels_per_meter > 0:
        return px / pixels_per_meter
    return px  

def bbox_center(bbox: Tuple[float, float, float, float]) -> Tuple[int,int]:
    x1, y1, x2, y2 = bbox
    return int((x1 + x2) / 2), int((y1 + y2) / 2)

def distance_point_to_rect(px, py, rect):
    x1, y1, x2, y2 = rect
    if x1 <= px <= x2 and y1 <= py <= y2:
        return 0.0
    dx = max(x1 - px, 0, px - x2)
    dy = max(y1 - py, 0, py - y2)
    return math.hypot(dx, dy)


tracker = DeepSort(max_age=30)

dwell_times = {}  

def process_detections_and_track(frame, dets_for_tracker: List[Tuple[List[float], float, object]], net_display_scale=1.0):
    """
    dets_for_tracker: list of detections formatted for DeepSort:
        [ ([x1, y1, x2, y2], confidence, label), ... ]
    Returns (annotated_frame, proximity_info)
    """
    global dwell_times
    raw_dets = dets_for_tracker if dets_for_tracker is not None else []

    # Update tracks
    try:
        results = tracker.update_tracks(raw_dets, frame=frame)  
    except Exception as e:
        st.warning(f"Tracker update error: {e}")
        results = []

    annotated = frame.copy()

    people_tracks = {}  
    other_detections = []  

    #tracked people
    for track in results:
        try:
            if not track.is_confirmed():
                continue
            tid = track.track_id
            l, t, r, b = track.to_ltrb()
            people_tracks[tid] = (int(l), int(t), int(r), int(b))
        except Exception:
            continue

    # proximity results
    proximity_info = {
        "close_pairs": [],         
        "zone_alerts": [],         
        "object_alerts": [],       
        "people_centroids": {},    
    }

    # People centroids
    for tid, bbox in people_tracks.items():
        cx, cy = bbox_center(bbox)
        proximity_info["people_centroids"][tid] = (cx, cy)

    # PEOPLE-TO-PEOPLE proximity
    if "People proximity" in analytics_option:
        for (id1, c1), (id2, c2) in combinations(proximity_info["people_centroids"].items(), 2):
            px_dist = pixel_distance(c1, c2)
            real_dist = px_to_m(px_dist)
            if pixels_per_meter and pixels_per_meter > 0:
                dist_m = real_dist
            else:
                dist_m = px_dist

            if pixels_per_meter and pixels_per_meter > 0:
                is_close = (dist_m <= people_threshold_m)
            else:
                # interpret threshold as pixels if uncalibrated
                is_close = (dist_m <= people_threshold_m)

            if is_close:
                proximity_info["close_pairs"].append((id1, id2, dist_m, (c1, c2)))
                # draw line
                cv2.line(annotated, c1, c2, (0,0,255), 2)
                mid = (int((c1[0]+c2[0])/2), int((c1[1]+c2[1])/2))
                txt = f"{dist_m:.1f}" + ("m" if pixels_per_meter>0 else "px")
                cv2.putText(annotated, txt, mid, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)
            else:
                # optional: draw faint green line for safe pairs
                cv2.line(annotated, c1, c2, (0,255,0), 1)

    # ZONE proximity & dwell
    if "Person-to-zone" in analytics_option:
        x1, y1, x2, y2 = ZONE
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0,0,255), 2)
        for tid, bbox in people_tracks.items():
            cx, cy = proximity_info["people_centroids"][tid]
            dist_px = distance_point_to_rect(cx, cy, ZONE)
            dist_m = px_to_m(dist_px)
            if pixels_per_meter and pixels_per_meter > 0:
                is_near = dist_m <= zone_threshold_m
            else:
                is_near = dist_px <= zone_threshold_m 

            if is_near:
                proximity_info["zone_alerts"].append((tid, dist_m, bbox))

                if tid not in dwell_times:
                    dwell_times[tid] = 0
                dwell_times[tid] += 1

                cv2.rectangle(annotated, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0,0,255), 2)
                label_txt = f'ID {tid} D:{(dist_m if pixels_per_meter>0 else dist_px):.1f}'
                cv2.putText(annotated, label_txt, (bbox[0], bbox[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)
            else:

                cv2.rectangle(annotated, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (255,0,0), 2)
                cv2.putText(annotated, f'ID {tid}', (bbox[0], bbox[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 1)

    return annotated, proximity_info


if uploaded_file is None:
    st.warning("Please upload a CCTV video from the sidebar to start analysis.")
else:
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile.write(uploaded_file.read())
    video_path = tfile.name

    net, output_layers = load_network(weights_path, config_path)

    cap = cv2.VideoCapture(video_path)
    frame_placeholder = st.empty()
    stats_placeholder = st.empty()
    info_col1, info_col2 = st.columns(2)

    scale_display = 0.6

    frame_count = 0
    start_t = time.time()

    # for person-to-object 
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        height, width = frame.shape[:2]

        blob = cv2.dnn.blobFromImage(frame, 1/255.0, input_size, swapRB=True, crop=False)
        net.setInput(blob)
        outs = net.forward(output_layers)

        detected_boxes_all = []

        for out in outs:
            for detection in out:
                if len(detection) < 6:
                    continue
                scores = detection[5:]
                class_id = int(np.argmax(scores))
                confidence = float(scores[class_id])
                if confidence < confidence_thresh:
                    continue
                cx = int(detection[0] * width)
                cy = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                x1 = int(cx - w/2)
                y1 = int(cy - h/2)
                x2 = x1 + w
                y2 = y1 + h
                detected_boxes_all.append((x1, y1, x2, y2, confidence, class_id))
        person_detections = []
        frame_objects = []  
        for (x1, y1, x2, y2, conf, cls) in detected_boxes_all:
            if cls == 0:
                person_detections.append(([float(x1), float(y1), float(x2), float(y2)], float(conf), "person"))
            else:
                frame_objects.append(((x1, y1, x2, y2), cls, conf))

        tracker_input = person_detections if len(person_detections) > 0 else []

        annotated_frame, prox_info = process_detections_and_track(frame, tracker_input)

        if "Person-to-object" in analytics_option and len(frame_objects) > 0:

            people_centroids = prox_info["people_centroids"]  

            for obj_bbox, cls, conf in frame_objects:
                if OBJECT_CLASS_IDX and (cls not in OBJECT_CLASS_IDX):
                    continue  
                obj_cx, obj_cy = bbox_center(obj_bbox)
                for pid, pcent in people_centroids.items():
                    px_dist = pixel_distance(pcent, (obj_cx, obj_cy))
                    dist_m = px_to_m(px_dist)
                    if pixels_per_meter and pixels_per_meter > 0:
                        is_close = dist_m <= object_threshold_m
                    else:
                        is_close = px_dist <= object_threshold_m  
                    if is_close:
                        cv2.line(annotated_frame, pcent, (obj_cx, obj_cy), (0,0,255), 2)
                        cv2.rectangle(annotated_frame, (obj_bbox[0], obj_bbox[1]), (obj_bbox[2], obj_bbox[3]), (0,165,255), 2)
                        label = COCO_NAMES[cls] if 0 <= cls < len(COCO_NAMES) else str(cls)
                        txt = f"{label} {dist_m:.2f}" if pixels_per_meter>0 else f"{label} {px_dist:.0f}px"
                        cv2.putText(annotated_frame, txt, (obj_bbox[0], obj_bbox[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,165,255), 2)
                        p_bbox = None
                        p_bbox = None
                        prox_info["object_alerts"].append((pid, cls, dist_m, p_bbox, obj_bbox))

        # resizing & convert
        display_frame = cv2.resize(annotated_frame, None, fx=scale_display, fy=scale_display)
        display_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(display_frame, channels='RGB')

        # stats
        with stats_placeholder.container():
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Frame", frame_count)
            with col2:
                elapsed = time.time() - start_t
                fps = frame_count / elapsed if elapsed > 0 else 0.0
                st.metric("FPS (approx)", f"{fps:.1f}")
            with col3:
                st.metric("Close pairs (cur)", len(prox_info["close_pairs"]))

            st.write("### Alerts")
            st.write(f"- People close pairs: {len(prox_info['close_pairs'])}")
            st.write(f"- Zone alerts (people near/in zone): {len(prox_info['zone_alerts'])}")
            st.write(f"- Person-to-object alerts: {len(prox_info['object_alerts'])}")

    cap.release()
    st.success("Processing finished.")
    
    if "Person-to-zone" in analytics_option and dwell_times:
        st.write("### Dwell times (frames spent in zone)")
        dwell_table = [{"track_id": k, "frames_in_zone": v} for k, v in dwell_times.items()]
        st.table(dwell_table)
