"""Script to create streamlit_best_ui.py with optimized UI"""

code = r'''import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from datetime import datetime
import os
import tempfile
import pandas as pd

st.set_page_config(
    page_title="Traffic Violation Detection",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .main { background: linear-gradient(135deg, rgb(102,126,234) 0%, rgb(118,75,162) 100%); }
    .block-container { background: white; border-radius: 20px; padding: 2rem; max-width: 95%; }
    div[data-testid="metric-container"] {
        background: linear-gradient(135deg, rgb(102,126,234) 0%, rgb(118,75,162) 100%);
        padding: 1rem; border-radius: 10px;
    }
    div[data-testid="metric-container"] label { color: white !important; font-size: 0.9rem !important; }
    div[data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: white !important; font-size: 1.8rem !important;
    }
    .stButton>button {
        background: linear-gradient(135deg, rgb(102,126,234) 0%, rgb(118,75,162) 100%);
        color: white; font-size: 1.2rem; padding: 0.75rem 2rem; border-radius: 10px;
        border: none; font-weight: bold;
    }
    .stButton>button:hover {
        background: linear-gradient(135deg, rgb(118,75,162) 0%, rgb(102,126,234) 100%);
    }
    /* Fixed video container */
    .video-container {
        position: sticky;
        top: 20px;
        background: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        z-index: 100;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 style='text-align:center; color:rgb(102,126,234); margin-bottom: 0;'>🚨 Traffic Violation Detection</h1>", unsafe_allow_html=True)
st.markdown("""
<div style='background: linear-gradient(135deg, rgb(102,126,234) 0%, rgb(118,75,162) 100%); padding: 1rem; border-radius: 10px; color: white; text-align: center; margin: 1rem 0;'>
    <h4 style='margin: 0; color: white;'>ONLY Motorcycles Without Helmets | No Duplicates | License Plate Capture</h4>
</div>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return YOLO("runs/detect/helmet_detection/weights/best.pt")

model = load_model()

def calculate_iou(box1, box2):
    """Calculate Intersection over Union between two bounding boxes"""
    x1_max = max(box1[0], box2[0])
    y1_max = max(box1[1], box2[1])
    x2_min = min(box1[2], box2[2])
    y2_min = min(box1[3], box2[3])
    
    intersection = max(0, x2_min - x1_max) * max(0, y2_min - y1_max)
    
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0

def is_overlapping(box1, box2, threshold=0.3):
    """Check if two boxes overlap significantly"""
    iou = calculate_iou(box1, box2)
    return iou > threshold

uploaded_file = st.file_uploader("📹 Upload Traffic Video", type=["mp4", "avi", "mov"])

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
        tmp_file.write(uploaded_file.read())
        video_path = tmp_file.name
    
    if st.button("🚀 START DETECTION", use_container_width=True):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"violation_reports/{timestamp}"
        os.makedirs(f"{output_dir}/violations", exist_ok=True)
        
        cap = cv2.VideoCapture(video_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        output_video = f"{output_dir}/annotated_video.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
        
        tracked_violations = {}
        violation_cooldown = fps * 3
        violation_count = 0
        plates_captured = 0
        
        # Create 2-column layout: Left for video, Right for metrics
        col_video, col_metrics = st.columns([2, 1])
        
        with col_video:
            st.markdown('<div class="video-container">', unsafe_allow_html=True)
            video_placeholder = st.empty()
            progress_bar = st.progress(0)
            status_text = st.empty()
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col_metrics:
            st.markdown("### 📊 Live Statistics")
            metric1 = st.empty()
            metric2 = st.empty()
            metric3 = st.empty()
            
            st.markdown("### 🚨 Recent Violations")
            violations_container = st.container()
        
        frame_count = 0
        recent_violations = []
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            results = model(frame, conf=0.5, iou=0.45, verbose=False)
            
            motorcyclists = []
            helmets = []
            license_plates = []
            
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    cls_id = int(box.cls[0])
                    class_name = model.names[cls_id]
                    bbox = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0])
                    
                    if class_name == "motorcyclist":
                        motorcyclists.append({"bbox": bbox, "conf": conf})
                    elif class_name == "helmet":
                        helmets.append({"bbox": bbox})
                    elif class_name == "license_plate":
                        license_plates.append({"bbox": bbox})
            
            for moto in motorcyclists:
                moto_bbox = moto["bbox"]
                
                has_helmet = False
                for helmet in helmets:
                    if is_overlapping(moto_bbox, helmet["bbox"], threshold=0.2):
                        has_helmet = True
                        break
                
                if not has_helmet:
                    is_duplicate = False
                    for tracked_frame, tracked_bbox in tracked_violations.items():
                        if frame_count - tracked_frame < violation_cooldown:
                            if calculate_iou(moto_bbox, tracked_bbox) > 0.6:
                                is_duplicate = True
                                break
                    
                    if not is_duplicate:
                        violation_count += 1
                        tracked_violations[frame_count] = moto_bbox
                        
                        x1, y1, x2, y2 = map(int, moto_bbox)
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(width, x2), min(height, y2)
                        
                        if x2 > x1 and y2 > y1:
                            violator_img = frame[y1:y2, x1:x2]
                            violator_path = f"{output_dir}/violations/violator_{violation_count}.jpg"
                            cv2.imwrite(violator_path, violator_img)
                            recent_violations.append({
                                'id': violation_count,
                                'frame': frame_count,
                                'path': violator_path
                            })
                        
                        for plate in license_plates:
                            if is_overlapping(moto_bbox, plate["bbox"], threshold=0.1):
                                px1, py1, px2, py2 = map(int, plate["bbox"])
                                px1, py1 = max(0, px1), max(0, py1)
                                px2, py2 = min(width, px2), min(height, py2)
                                
                                if px2 > px1 and py2 > py1:
                                    plate_img = frame[py1:py2, px1:px2]
                                    plate_enhanced = cv2.resize(plate_img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
                                    cv2.imwrite(f"{output_dir}/violations/plate_{violation_count}.jpg", plate_enhanced)
                                    plates_captured += 1
                                break
                        
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                        cv2.putText(frame, f"VIOLATION #{violation_count}", (x1, max(y1-10, 20)),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                else:
                    x1, y1, x2, y2 = map(int, moto_bbox)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, "SAFE", (x1, max(y1-10, 20)),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            out.write(frame)
            
            # Update UI every 10 frames
            if frame_count % 10 == 0 or frame_count == total_frames:
                progress = int((frame_count / total_frames) * 100)
                
                with col_video:
                    # Update video preview in fixed container
                    preview_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    preview_frame = cv2.resize(preview_frame, (960, 540))
                    video_placeholder.image(preview_frame, use_column_width=True)
                    progress_bar.progress(progress)
                    status_text.markdown(f"**Processing:** Frame {frame_count}/{total_frames} ({progress}%)")
                
                with col_metrics:
                    # Update metrics
                    metric1.metric("Frames Processed", f"{frame_count}/{total_frames}")
                    metric2.metric("Violations Detected", violation_count)
                    metric3.metric("License Plates", plates_captured)
                    
                    # Show last 3 violations
                    if recent_violations:
                        with violations_container:
                            for v in recent_violations[-3:]:
                                if os.path.exists(v['path']):
                                    st.image(v['path'], caption=f"Violation #{v['id']} (Frame {v['frame']})", width=200)
        
        cap.release()
        out.release()
        
        # Final Results Section
        st.markdown("---")
        st.success(f"✅ Detection Complete! {violation_count} violations found in {total_frames/fps:.2f} seconds of video.")
        
        # Results in 2 columns
        res_col1, res_col2 = st.columns([1, 1])
        
        with res_col1:
            st.markdown("### 📊 Detection Summary")
            report_lines = [
                f"**Timestamp:** {timestamp}",
                f"**Total Frames:** {total_frames}",
                f"**Video Duration:** {total_frames/fps:.2f} seconds",
                f"**Violations Detected:** {violation_count}",
                f"**License Plates Captured:** {plates_captured}",
                "",
                "**Detection Parameters:**",
                "- Confidence: 0.5",
                "- IoU Threshold: 0.45",
                "- Deduplication Cooldown: 3 seconds",
                "- Helmet Overlap: 0.2 (strict)",
                "- Duplicate IoU: 0.6 (strict)"
            ]
            for line in report_lines:
                st.markdown(line)
        
        with res_col2:
            st.markdown("### 📁 Output Files")
            st.info(f"📂 **Folder:** `{output_dir}`")
            st.markdown(f"🎥 **Annotated Video:** `annotated_video.mp4`")
            st.markdown(f"📄 **Report:** `violation_report.txt`")
            st.markdown(f"📸 **Violation Images:** `violations/` folder")
        
        # Generate and save report
        report_text_lines = [
            "Traffic Violation Detection Report",
            "="*50,
            f"Timestamp: {timestamp}",
            f"Total Frames: {total_frames}",
            f"Video Duration: {total_frames/fps:.2f} seconds",
            f"Violations Detected: {violation_count}",
            f"License Plates Captured: {plates_captured}",
            "Detection Parameters:",
            "  - Confidence: 0.5",
            "  - IoU Threshold: 0.45",
            "  - Deduplication Cooldown: 3 seconds",
            "  - Helmet Overlap Threshold: 0.2 (stricter)",
            "  - Duplicate IoU Threshold: 0.6 (stricter)",
            "="*50,
            ""
        ]
        
        for vid_id in range(1, violation_count + 1):
            report_text_lines.append(f"Violation #{vid_id}:")
            report_text_lines.append(f"  - Violator Image: violations/violator_{vid_id}.jpg")
            if os.path.exists(f"{output_dir}/violations/plate_{vid_id}.jpg"):
                report_text_lines.append(f"  - License Plate: violations/plate_{vid_id}.jpg")
            report_text_lines.append("")
        
        report_text = "\n".join(report_text_lines)
        
        with open(f"{output_dir}/violation_report.txt", "w") as f:
            f.write(report_text)
        
        # Sample Violations Gallery
        if violation_count > 0:
            st.markdown("---")
            st.markdown("### 🚨 Violations Gallery")
            
            # Show violations in grid
            cols_per_row = 4
            num_to_show = min(12, violation_count)
            
            for i in range(0, num_to_show, cols_per_row):
                cols = st.columns(cols_per_row)
                for j in range(cols_per_row):
                    vid_num = i + j + 1
                    if vid_num > num_to_show:
                        break
                    
                    with cols[j]:
                        violator_path = f"{output_dir}/violations/violator_{vid_num}.jpg"
                        plate_path = f"{output_dir}/violations/plate_{vid_num}.jpg"
                        
                        st.markdown(f"**Violation #{vid_num}**")
                        if os.path.exists(violator_path):
                            st.image(violator_path, use_column_width=True)
                        if os.path.exists(plate_path):
                            st.image(plate_path, caption="License Plate", use_column_width=True)

st.markdown("---")
st.markdown("<p style='text-align:center; color:gray; font-size:0.9rem;'>🛡️ Traffic Violation Detection System | Powered by YOLOv8 | Built with Streamlit</p>", unsafe_allow_html=True)
'''

# Write to file
with open("s:/Helmet Detection/streamlit_best_ui.py", "w", encoding="utf-8") as f:
    f.write(code)

print("✅ streamlit_best_ui.py created successfully!")
print("🚀 Run it with: streamlit run streamlit_best_ui.py")
