"""
Traffic Violation Detection System - Streamlit UI
Detects motorcyclists without helmets, extracts number plates, and generates violation reports
"""

import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
import tempfile
import os
from datetime import datetime
import pandas as pd
from collections import defaultdict
import easyocr
import uuid
from io import BytesIO
import base64

# Page configuration
st.set_page_config(
    page_title="Traffic Violation Detection System",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stAlert {
        margin-top: 1rem;
    }
    .violation-card {
        background-color: #f8d7da;
        border: 2px solid #f5c6cb;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
    }
    .compliant-card {
        background-color: #d4edda;
        border: 2px solid #c3e6cb;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
    }
    .stats-box {
        background-color: #e7f3ff;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    </style>
    """, unsafe_allow_html=True)


class ViolationTracker:
    """Track vehicles to prevent duplicate violations"""
    
    def __init__(self, iou_threshold=0.5, max_frames=30):
        self.tracked_vehicles = {}  # {vehicle_id: {'bbox': [], 'frames_since_last': 0, 'violation_logged': False}}
        self.iou_threshold = iou_threshold
        self.max_frames = max_frames
        self.next_id = 1
        
    def calculate_iou(self, box1, box2):
        """Calculate Intersection over Union"""
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2
        
        # Calculate intersection
        xi_min = max(x1_min, x2_min)
        yi_min = max(y1_min, y2_min)
        xi_max = min(x1_max, x2_max)
        yi_max = min(y1_max, y2_max)
        
        if xi_max < xi_min or yi_max < yi_min:
            return 0.0
        
        intersection = (xi_max - xi_min) * (yi_max - yi_min)
        
        # Calculate union
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union = box1_area + box2_area - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def update(self, motorcyclist_boxes, has_violation):
        """Update tracked vehicles and return new violations"""
        # Increment frames_since_last for all tracked vehicles
        for vid in list(self.tracked_vehicles.keys()):
            self.tracked_vehicles[vid]['frames_since_last'] += 1
            
            # Remove vehicles not seen for max_frames
            if self.tracked_vehicles[vid]['frames_since_last'] > self.max_frames:
                del self.tracked_vehicles[vid]
        
        new_violations = []
        
        for box in motorcyclist_boxes:
            # Find matching tracked vehicle
            matched_id = None
            max_iou = 0
            
            for vid, data in self.tracked_vehicles.items():
                iou = self.calculate_iou(box, data['bbox'])
                if iou > max_iou and iou > self.iou_threshold:
                    max_iou = iou
                    matched_id = vid
            
            if matched_id is not None:
                # Update existing vehicle
                self.tracked_vehicles[matched_id]['bbox'] = box
                self.tracked_vehicles[matched_id]['frames_since_last'] = 0
                
                # Log violation only if not already logged and there's a violation
                if has_violation and not self.tracked_vehicles[matched_id]['violation_logged']:
                    self.tracked_vehicles[matched_id]['violation_logged'] = True
                    new_violations.append({'vehicle_id': matched_id, 'bbox': box})
            else:
                # New vehicle
                vehicle_id = self.next_id
                self.next_id += 1
                
                self.tracked_vehicles[vehicle_id] = {
                    'bbox': box,
                    'frames_since_last': 0,
                    'violation_logged': has_violation
                }
                
                if has_violation:
                    new_violations.append({'vehicle_id': vehicle_id, 'bbox': box})
        
        return new_violations


class TrafficViolationSystem:
    """Main system for traffic violation detection"""
    
    def __init__(self, model_path, confidence=0.3):
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.reader = None  # OCR reader initialized on demand
        self.violation_records = []
        
    def initialize_ocr(self):
        """Initialize OCR reader (lazy loading)"""
        if self.reader is None:
            with st.spinner("Initializing OCR system..."):
                self.reader = easyocr.Reader(['en'], gpu=False)
    
    def extract_number_plate(self, image, plate_box):
        """Extract and read number plate using OCR"""
        self.initialize_ocr()
        
        x1, y1, x2, y2 = map(int, plate_box)
        
        # Add padding
        padding = 5
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(image.shape[1], x2 + padding)
        y2 = min(image.shape[0], y2 + padding)
        
        plate_img = image[y1:y2, x1:x2]
        
        # Preprocess for better OCR
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        
        # OCR
        try:
            results = self.reader.readtext(gray)
            if results:
                # Get text with highest confidence
                plate_text = ' '.join([res[1] for res in results])
                confidence = max([res[2] for res in results])
                return plate_text.strip(), confidence, plate_img
        except:
            pass
        
        return "UNKNOWN", 0.0, plate_img
    
    def detect_frame(self, frame):
        """Detect objects in a single frame"""
        results = self.model.predict(frame, conf=self.confidence, verbose=False)
        
        detections = {
            'motorcyclists': [],
            'helmets': [],
            'plates': []
        }
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                class_id = int(box.cls[0])
                conf = float(box.conf[0])
                bbox = box.xyxy[0].cpu().numpy()
                
                if class_id == 0:  # helmet
                    detections['helmets'].append({'bbox': bbox, 'conf': conf})
                elif class_id == 1:  # license_plate
                    detections['plates'].append({'bbox': bbox, 'conf': conf})
                elif class_id == 2:  # motorcyclist
                    detections['motorcyclists'].append({'bbox': bbox, 'conf': conf})
        
        return detections, results
    
    def check_violation(self, detections):
        """
        Check if there's a helmet violation
        A violation occurs when we detect a motorcyclist but NO helmet nearby
        """
        motorcyclists = detections['motorcyclists']
        helmets = detections['helmets']
        
        if not motorcyclists:
            return False  # No motorcyclist, no violation
        
        if not helmets:
            return True  # Motorcyclist without helmet = VIOLATION
        
        # Check if helmets overlap with motorcyclists (IoU-based approach)
        # A motorcyclist is compliant if their bounding box overlaps with a helmet
        for motorcyclist in motorcyclists:
            m_bbox = motorcyclist['bbox']
            
            # Check if any helmet overlaps with this motorcyclist
            has_helmet = False
            for helmet in helmets:
                h_bbox = helmet['bbox']
                
                # Check for bounding box overlap (IoU > 0 means they overlap)
                x_left = max(m_bbox[0], h_bbox[0])
                y_top = max(m_bbox[1], h_bbox[1])
                x_right = min(m_bbox[2], h_bbox[2])
                y_bottom = min(m_bbox[3], h_bbox[3])
                
                if x_right > x_left and y_bottom > y_top:
                    # Boxes overlap - helmet is on/near this motorcyclist
                    has_helmet = True
                    break
            
            # If this motorcyclist has no overlapping helmet, it's a violation
            if not has_helmet:
                return True
        
        return False  # All motorcyclists have helmets
    
    def draw_detections(self, frame, detections, violation, tracked_zones=None):
        """Draw bounding boxes and labels on frame"""
        annotated = frame.copy()
        
        motorcyclists = detections['motorcyclists']
        helmets = detections['helmets']
        
        # Check each motorcyclist individually for helmet
        for det in motorcyclists:
            m_bbox = det['bbox']
            x1, y1, x2, y2 = map(int, m_bbox)
            
            # Check if this specific motorcyclist has a helmet
            has_helmet = False
            for helmet in helmets:
                h_bbox = helmet['bbox']
                
                # Check for overlap
                x_left = max(m_bbox[0], h_bbox[0])
                y_top = max(m_bbox[1], h_bbox[1])
                x_right = min(m_bbox[2], h_bbox[2])
                y_bottom = min(m_bbox[3], h_bbox[3])
                
                if x_right > x_left and y_bottom > y_top:
                    has_helmet = True
                    break
            
            # Draw box: RED if no helmet, GREEN if has helmet
            color = (0, 255, 0) if has_helmet else (0, 0, 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            status = "✓ Has Helmet" if has_helmet else "⚠ NO HELMET!"
            label = f"{status} {det['conf']:.2f}"
            
            # Background for text
            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated, (x1, y1 - text_height - 10), (x1 + text_width, y1), color, -1)
            cv2.putText(annotated, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw helmets (cyan/light blue)
        for det in helmets:
            bbox = det['bbox']
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 255, 0), 2)
            label = f"Helmet {det['conf']:.2f}"
            cv2.putText(annotated, label, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        
        # Draw license plates (yellow)
        for det in detections['plates']:
            bbox = det['bbox']
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 255), 2)
            label = f"Plate {det['conf']:.2f}"
            cv2.putText(annotated, label, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        
        # Draw tracking zones if provided
        if tracked_zones:
            for zone_id, zone_box in tracked_zones.items():
                x1, y1, x2, y2 = map(int, zone_box)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 0, 255), 2)
                cv2.putText(annotated, f"Vehicle #{zone_id}", (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        
        # Add status banner at top
        if violation:
            # RED banner for violations
            cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 60), (0, 0, 255), -1)
            cv2.putText(annotated, "⚠️ VIOLATION: NO HELMET DETECTED!", (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        else:
            if len(detections['motorcyclists']) > 0:
                # GREEN banner when helmets are detected
                cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 60), (0, 255, 0), -1)
                cv2.putText(annotated, "✓ COMPLIANT - HELMET DETECTED", (20, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        
        return annotated
    
    def process_image(self, image):
        """Process a single image"""
        detections, results = self.detect_frame(image)
        violation = self.check_violation(detections)
        annotated = self.draw_detections(image, detections, violation)
        
        # Extract number plates if violation
        plate_info = []
        if violation and detections['plates']:
            for plate_det in detections['plates']:
                plate_text, ocr_conf, plate_img = self.extract_number_plate(
                    image, plate_det['bbox']
                )
                plate_info.append({
                    'text': plate_text,
                    'confidence': ocr_conf,
                    'image': plate_img,
                    'bbox': plate_det['bbox']
                })
        
        return annotated, violation, detections, plate_info
    
    def process_video(self, video_path, progress_bar, status_text, frame_placeholder):
        """Process video with duplicate prevention"""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            st.error("Failed to open video file")
            return None
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Initialize tracker
        tracker = ViolationTracker(iou_threshold=0.5, max_frames=30)
        
        # Temporary output file
        output_path = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        violation_frames = []
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Update progress
            progress = frame_count / total_frames
            progress_bar.progress(progress)
            status_text.text(f"Processing frame {frame_count}/{total_frames}")
            
            # Detect
            detections, _ = self.detect_frame(frame)
            violation = self.check_violation(detections)
            
            # Track vehicles and get new violations
            motorcyclist_boxes = [d['bbox'] for d in detections['motorcyclists']]
            new_violations = tracker.update(motorcyclist_boxes, violation)
            
            # Get current tracked zones for visualization
            tracked_zones = {vid: data['bbox'] for vid, data in tracker.tracked_vehicles.items()}
            
            # Draw annotations
            annotated = self.draw_detections(frame, detections, violation, tracked_zones)
            
            # Log new violations
            for viol in new_violations:
                # Extract plate info
                plate_info = []
                if detections['plates']:
                    for plate_det in detections['plates']:
                        plate_text, ocr_conf, plate_img = self.extract_number_plate(
                            frame, plate_det['bbox']
                        )
                        plate_info.append({
                            'text': plate_text,
                            'confidence': ocr_conf,
                            'image': plate_img
                        })
                
                violation_record = {
                    'vehicle_id': viol['vehicle_id'],
                    'frame': frame_count,
                    'timestamp': frame_count / fps,
                    'captured_image': frame.copy(),
                    'annotated_image': annotated.copy(),
                    'plate_info': plate_info,
                    'datetime': datetime.now()
                }
                
                violation_frames.append(violation_record)
            
            # Write frame
            out.write(annotated)
            
            # Update display every 10 frames
            if frame_count % 10 == 0:
                frame_placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), 
                                       channels="RGB", use_column_width=True)
        
        cap.release()
        out.release()
        
        return {
            'output_path': output_path,
            'total_frames': frame_count,
            'violations': violation_frames,
            'fps': fps
        }


def generate_html_report(violations, system_name="Traffic Violation Detection System"):
    """Generate HTML report with images"""
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Traffic Violation Report</title>
        <style>
            body {{
                font-family: Arial, sans-serif;
                margin: 20px;
                background-color: #f5f5f5;
            }}
            .header {{
                background-color: #1f77b4;
                color: white;
                padding: 20px;
                text-align: center;
                border-radius: 10px;
            }}
            .summary {{
                background-color: white;
                padding: 20px;
                margin: 20px 0;
                border-radius: 10px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }}
            .violation {{
                background-color: white;
                padding: 20px;
                margin: 20px 0;
                border-left: 5px solid #ff4444;
                border-radius: 5px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }}
            .violation-header {{
                font-size: 18px;
                font-weight: bold;
                color: #ff4444;
                margin-bottom: 10px;
            }}
            .image-container {{
                display: flex;
                gap: 20px;
                margin: 15px 0;
                flex-wrap: wrap;
            }}
            .image-box {{
                flex: 1;
                min-width: 300px;
            }}
            .image-box img {{
                width: 100%;
                border-radius: 5px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.2);
            }}
            .plate-info {{
                background-color: #fff3cd;
                padding: 10px;
                margin: 10px 0;
                border-radius: 5px;
                border: 1px solid #ffc107;
            }}
            table {{
                width: 100%;
                border-collapse: collapse;
                margin: 10px 0;
            }}
            th, td {{
                padding: 12px;
                text-align: left;
                border-bottom: 1px solid #ddd;
            }}
            th {{
                background-color: #1f77b4;
                color: white;
            }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>🚦 {system_name}</h1>
            <h2>Traffic Violation Report</h2>
            <p>Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>
        
        <div class="summary">
            <h2>Summary</h2>
            <table>
                <tr>
                    <th>Metric</th>
                    <th>Value</th>
                </tr>
                <tr>
                    <td>Total Violations Detected</td>
                    <td><strong>{len(violations)}</strong></td>
                </tr>
                <tr>
                    <td>Report Generated</td>
                    <td>{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</td>
                </tr>
            </table>
        </div>
    """
    
    for idx, violation in enumerate(violations, 1):
        # Convert images to base64
        _, buffer = cv2.imencode('.jpg', violation['annotated_image'])
        img_base64 = base64.b64encode(buffer).decode()
        
        plate_images_html = ""
        plate_text_html = ""
        
        if violation['plate_info']:
            for pidx, plate in enumerate(violation['plate_info']):
                _, pbuffer = cv2.imencode('.jpg', plate['image'])
                plate_base64 = base64.b64encode(pbuffer).decode()
                plate_images_html += f"""
                <div class="image-box">
                    <h4>License Plate {pidx + 1}</h4>
                    <img src="data:image/jpeg;base64,{plate_base64}" />
                </div>
                """
                plate_text_html += f"""
                <div class="plate-info">
                    <strong>Plate {pidx + 1}:</strong> {plate['text']} 
                    (Confidence: {plate['confidence']:.2%})
                </div>
                """
        else:
            plate_text_html = '<div class="plate-info">⚠️ No license plate detected</div>'
        
        html += f"""
        <div class="violation">
            <div class="violation-header">
                Violation #{idx} - Vehicle ID: {violation['vehicle_id']}
            </div>
            
            <table>
                <tr>
                    <td><strong>Timestamp:</strong></td>
                    <td>{violation['timestamp']:.2f} seconds (Frame {violation['frame']})</td>
                </tr>
                <tr>
                    <td><strong>Date & Time:</strong></td>
                    <td>{violation['datetime'].strftime('%Y-%m-%d %H:%M:%S')}</td>
                </tr>
            </table>
            
            {plate_text_html}
            
            <div class="image-container">
                <div class="image-box">
                    <h4>Violation Capture</h4>
                    <img src="data:image/jpeg;base64,{img_base64}" />
                </div>
                {plate_images_html}
            </div>
        </div>
        """
    
    html += """
    </body>
    </html>
    """
    
    return html


def main():
    st.title("🚦 Traffic Violation Detection System")
    st.markdown("### Helmet Detection & Number Plate Recognition")
    
    # Sidebar
    st.sidebar.header("⚙️ Configuration")
    
    # Model upload/selection
    st.sidebar.subheader("🤖 Model Configuration")
    
    # Check for default model paths (both Windows and Linux)
    default_paths = [
        "runs/detect/helmet_detection/weights/best.pt",
        "exported_models/best.pt",
        "best.pt",
        "models/best.pt"
    ]
    
    model_path = None
    for path in default_paths:
        if os.path.exists(path):
            model_path = path
            st.sidebar.success(f"✅ Model found: {path}")
            break
    
    # If no model found, allow upload
    if model_path is None:
        st.sidebar.warning("⚠️ No model found. Please upload your model file.")
        uploaded_model = st.sidebar.file_uploader(
            "Upload YOLOv8 Model (.pt file)",
            type=['pt'],
            help="Upload your trained best.pt model file"
        )
        
        if uploaded_model:
            # Save uploaded model
            model_path = "uploaded_model.pt"
            with open(model_path, "wb") as f:
                f.write(uploaded_model.read())
            st.sidebar.success("✅ Model uploaded successfully!")
        else:
            st.error("🚫 Please upload a model file to continue.")
            st.info("""
            **How to get the model:**
            1. Train your YOLOv8 model or use the notebook provided
            2. Upload the `best.pt` file using the sidebar
            3. Or add `best.pt` to your repository root
            """)
            st.stop()
    
    # Allow manual path override
    manual_path = st.sidebar.text_input(
        "Or specify custom model path:",
        value="",
        help="Leave empty to use detected/uploaded model"
    )
    
    if manual_path and os.path.exists(manual_path):
        model_path = manual_path
        st.sidebar.info(f"Using custom path: {manual_path}")
    
    confidence = st.sidebar.slider(
        "Detection Confidence",
        min_value=0.1,
        max_value=1.0,
        value=0.3,
        step=0.05
    )
    
    enable_ocr = st.sidebar.checkbox("Enable Number Plate OCR", value=True)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📋 Instructions")
    st.sidebar.info("""
    1. Upload an image or video
    2. System will detect violations
    3. View live detection results
    4. Download violation report
    """)
    
    # Initialize system
    if not os.path.exists(model_path):
        st.error(f"Model not found at: {model_path}")
        st.stop()
    
    if 'system' not in st.session_state:
        with st.spinner("Loading detection model..."):
            st.session_state.system = TrafficViolationSystem(model_path, confidence)
    
    system = st.session_state.system
    
    # File upload
    st.header("📤 Upload Traffic Media")
    
    upload_type = st.radio("Select input type:", ["Image", "Video"])
    
    if upload_type == "Image":
        uploaded_file = st.file_uploader(
            "Upload traffic image",
            type=['jpg', 'jpeg', 'png'],
            help="Upload an image of traffic for violation detection"
        )
        
        if uploaded_file:
            # Read image
            image = Image.open(uploaded_file)
            image_np = np.array(image)
            image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
            
            # Display original
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("📷 Original Image")
                st.image(image, use_column_width=True)
            
            # Process
            with st.spinner("Analyzing image..."):
                annotated, violation, detections, plate_info = system.process_image(image_bgr)
            
            # Display results
            with col2:
                st.subheader("🔍 Detection Results")
                st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_column_width=True)
            
            # Statistics
            st.header("📊 Detection Statistics")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown('<div class="stats-box">', unsafe_allow_html=True)
                st.metric("Motorcyclists", len(detections['motorcyclists']))
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col2:
                st.markdown('<div class="stats-box">', unsafe_allow_html=True)
                st.metric("Helmets", len(detections['helmets']))
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col3:
                st.markdown('<div class="stats-box">', unsafe_allow_html=True)
                st.metric("License Plates", len(detections['plates']))
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col4:
                st.markdown('<div class="stats-box">', unsafe_allow_html=True)
                if violation:
                    st.metric("Status", "⚠️ VIOLATION")
                else:
                    st.metric("Status", "✅ COMPLIANT")
                st.markdown('</div>', unsafe_allow_html=True)
            
            # Violation details
            if violation:
                st.error("🚨 Traffic Violation Detected: Motorcyclist without helmet!")
                
                if plate_info and enable_ocr:
                    st.subheader("🔢 License Plate Information")
                    
                    for idx, plate in enumerate(plate_info, 1):
                        col1, col2 = st.columns([1, 2])
                        
                        with col1:
                            st.image(plate['image'], caption=f"Plate {idx}", 
                                   use_column_width=True)
                        
                        with col2:
                            st.markdown(f"""
                            **Plate Number:** `{plate['text']}`  
                            **OCR Confidence:** {plate['confidence']:.2%}
                            """)
                    
                    # Generate report
                    st.subheader("📄 Violation Report")
                    
                    violation_record = [{
                        'vehicle_id': 1,
                        'frame': 1,
                        'timestamp': 0,
                        'captured_image': image_bgr,
                        'annotated_image': annotated,
                        'plate_info': plate_info,
                        'datetime': datetime.now()
                    }]
                    
                    report_html = generate_html_report(violation_record)
                    
                    st.download_button(
                        label="📥 Download Violation Report (HTML)",
                        data=report_html,
                        file_name=f"violation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html",
                        mime="text/html"
                    )
                else:
                    st.warning("No license plate detected in the image")
            else:
                st.success("✅ No violations detected. All motorcyclists are wearing helmets!")
    
    else:  # Video processing
        uploaded_file = st.file_uploader(
            "Upload traffic video",
            type=['mp4', 'avi', 'mov'],
            help="Upload a video of traffic for violation detection"
        )
        
        if uploaded_file:
            # Save uploaded video
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            tfile.write(uploaded_file.read())
            video_path = tfile.name
            
            st.subheader("🎥 Processing Video")
            
            # Progress indicators
            progress_bar = st.progress(0)
            status_text = st.empty()
            frame_placeholder = st.empty()
            
            # Process video
            with st.spinner("Processing video..."):
                results = system.process_video(
                    video_path,
                    progress_bar,
                    status_text,
                    frame_placeholder
                )
            
            if results:
                progress_bar.empty()
                status_text.empty()
                
                st.success(f"✅ Video processing complete! Detected {len(results['violations'])} unique violations")
                
                # Display statistics
                st.header("📊 Video Statistics")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.markdown('<div class="stats-box">', unsafe_allow_html=True)
                    st.metric("Total Frames", results['total_frames'])
                    st.markdown('</div>', unsafe_allow_html=True)
                
                with col2:
                    st.markdown('<div class="stats-box">', unsafe_allow_html=True)
                    st.metric("Unique Violations", len(results['violations']))
                    st.markdown('</div>', unsafe_allow_html=True)
                
                with col3:
                    st.markdown('<div class="stats-box">', unsafe_allow_html=True)
                    duration = results['total_frames'] / results['fps']
                    st.metric("Duration", f"{duration:.1f}s")
                    st.markdown('</div>', unsafe_allow_html=True)
                
                # Show processed video
                st.subheader("📹 Processed Video")
                
                if os.path.exists(results['output_path']):
                    with open(results['output_path'], 'rb') as video_file:
                        video_bytes = video_file.read()
                        st.video(video_bytes)
                
                # Violation details
                if results['violations']:
                    st.header("🚨 Violation Records")
                    
                    for idx, violation in enumerate(results['violations'], 1):
                        with st.expander(f"Violation #{idx} - Vehicle ID {violation['vehicle_id']} (Frame {violation['frame']})"):
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                st.image(
                                    cv2.cvtColor(violation['annotated_image'], cv2.COLOR_BGR2RGB),
                                    caption="Violation Capture",
                                    use_column_width=True
                                )
                            
                            with col2:
                                st.markdown(f"""
                                **Vehicle ID:** {violation['vehicle_id']}  
                                **Frame:** {violation['frame']}  
                                **Timestamp:** {violation['timestamp']:.2f}s  
                                **Detected:** {violation['datetime'].strftime('%Y-%m-%d %H:%M:%S')}
                                """)
                                
                                if violation['plate_info']:
                                    st.markdown("### 🔢 License Plates")
                                    for pidx, plate in enumerate(violation['plate_info'], 1):
                                        st.image(plate['image'], 
                                               caption=f"Plate: {plate['text']} ({plate['confidence']:.1%})",
                                               use_column_width=True)
                                else:
                                    st.warning("No license plate detected")
                    
                    # Generate comprehensive report
                    st.header("📄 Generate Report")
                    
                    if st.button("📥 Generate Violation Report"):
                        with st.spinner("Generating report..."):
                            report_html = generate_html_report(results['violations'])
                            
                            st.download_button(
                                label="📥 Download Complete Report (HTML)",
                                data=report_html,
                                file_name=f"traffic_violations_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html",
                                mime="text/html"
                            )
                            
                            st.success("Report generated successfully!")
                else:
                    st.success("✅ No violations detected in the video!")


if __name__ == "__main__":
    main()
