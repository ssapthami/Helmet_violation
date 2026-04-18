# 🚦 Traffic Violation Detection System - Streamlit UI

A comprehensive traffic violation detection system that identifies motorcyclists without helmets, extracts number plates, and generates detailed violation reports with duplicate prevention.

## ✨ Features

### 🎯 Core Features
- **Image & Video Processing**: Upload images or videos for violation detection
- **Real-time Detection**: Live video processing with bounding boxes
- **Helmet Detection**: Automatically identifies motorcyclists without helmets
- **License Plate Recognition**: OCR-based number plate extraction
- **Duplicate Prevention**: Tracks vehicles across frames to avoid duplicate violations
- **Violation Reports**: Generate detailed HTML reports with images and data

### 🔍 Detection Capabilities
- ✅ Motorcyclist detection
- ✅ Helmet detection
- ✅ License plate detection
- ✅ Violation tracking (motorcyclist without helmet)
- ✅ Number plate OCR recognition

### 📊 Advanced Features
- **Vehicle Tracking**: Each vehicle is tracked with a unique ID
- **Tracking Zones**: Visual rectangles show tracked vehicles
- **Single Detection Rule**: Each bike appears in report only once
- **Frame-by-frame Analysis**: Processes every frame for accuracy
- **High-Quality Captures**: Saves clear images for violation evidence
- **Detailed Metadata**: Timestamps, frame numbers, and confidence scores

## 🚀 Installation

### 1. Install Dependencies

```bash
pip install -r requirements_streamlit.txt
```

### 2. Verify Model Path

Make sure your trained model is available at:
```
s:\Helmet Detection\runs\detect\helmet_detection\weights\best.pt
```

Or update the model path in the Streamlit sidebar when running the app.

## 📖 Usage

### Starting the Application

```bash
streamlit run streamlit_violation_app.py
```

The application will open in your default web browser at `http://localhost:8501`

### Using the System

#### For Image Processing:

1. **Select "Image" mode**
2. **Upload an image** (JPG, JPEG, PNG)
3. **View Results**:
   - Original vs Detected images side-by-side
   - Detection statistics (motorcyclists, helmets, plates)
   - Violation status
4. **If violation detected**:
   - View extracted license plates
   - Read OCR results
   - Download HTML violation report

#### For Video Processing:

1. **Select "Video" mode**
2. **Upload a video** (MP4, AVI, MOV)
3. **Watch live processing**:
   - Real-time frame updates
   - Progress bar
   - Frame counter
4. **View Results**:
   - Processed video with annotations
   - Total violations detected (unique vehicles only)
   - Frame-by-frame statistics
5. **Review Violations**:
   - Each violation shown with vehicle ID
   - Captured frames with clear images
   - License plate crops and OCR text
   - Timestamps and frame numbers
6. **Download Report**:
   - Complete HTML report with all violations
   - Embedded images and plate data
   - Professional formatting

## 🎨 UI Components

### Sidebar Configuration
- **Model Path**: Select your trained model
- **Detection Confidence**: Adjust detection threshold (0.1 - 1.0)
- **Enable OCR**: Toggle number plate recognition

### Main Interface
- **Upload Section**: Drag & drop or browse files
- **Live Detection**: Real-time processing display
- **Statistics Dashboard**: Key metrics at a glance
- **Violation Cards**: Detailed violation information
- **Report Generator**: One-click report download

## 🔧 How It Works

### Duplicate Prevention System

The system uses an **IoU (Intersection over Union) based tracker**:

1. **Vehicle Tracking**: Each detected motorcyclist gets a unique ID
2. **Frame-to-Frame Matching**: Tracks vehicles across frames using bounding box overlap
3. **Single Violation Rule**: Each vehicle is flagged only once
4. **Tracking Zones**: Purple rectangles show tracked vehicles
5. **Timeout Mechanism**: Removes vehicles after 30 frames (prevents memory buildup)

### Violation Detection Logic

```
IF motorcyclist detected AND helmet NOT detected:
    - Check if vehicle is already tracked
    - If new vehicle: Create new ID and log violation
    - If existing vehicle: Skip (already logged)
    - Extract license plate (if visible)
    - Run OCR on plate image
    - Save high-quality capture
```

### Drawing System

- **Green Box**: Compliant motorcyclist (wearing helmet)
- **Red Box**: Violation (motorcyclist without helmet)
- **Yellow Box**: License plate detected
- **Purple Box**: Tracked vehicle zone (with ID)
- **Green Banner**: "✓ COMPLIANT"
- **Red Banner**: "⚠️ TRAFFIC VIOLATION DETECTED!"

## 📋 Report Format

The HTML report includes:

### Summary Section
- Total violations detected
- Report generation timestamp
- Overall statistics

### Individual Violation Records
For each violation:
- **Vehicle ID**: Unique identifier
- **Timestamp**: Time in video (seconds)
- **Frame Number**: Exact frame of violation
- **Date & Time**: When violation was captured
- **Violation Image**: Full frame with annotations
- **License Plate Crops**: Close-up of each detected plate
- **OCR Text**: Extracted plate numbers with confidence
- **Visual Indicators**: Professional formatting with color coding

## ⚙️ Configuration Options

### In Code (streamlit_violation_app.py)

```python
# Tracking parameters
ViolationTracker(
    iou_threshold=0.5,    # IoU threshold for matching (0-1)
    max_frames=30         # Max frames before vehicle timeout
)

# Detection parameters
TrafficViolationSystem(
    model_path="path/to/model.pt",
    confidence=0.3        # Detection confidence threshold
)
```

### In UI (Sidebar)

- **Model Path**: Change detection model
- **Confidence**: Adjust detection sensitivity
- **Enable OCR**: Turn OCR on/off

## 📊 Output Files

### Generated Files:
1. **Processed Video**: `temp_output.mp4` with all annotations
2. **HTML Report**: `traffic_violations_YYYYMMDD_HHMMSS.html`
3. **Embedded Images**: All violation captures in report

## 🎯 Key Technical Features

### 1. **Efficient Video Processing**
- Processes videos frame-by-frame
- Real-time progress updates
- Optimized memory usage

### 2. **Smart OCR**
- Preprocessing for better accuracy
- Gaussian blur and thresholding
- 2x upscaling for small plates
- Confidence scoring

### 3. **Professional Reports**
- Base64 embedded images (no external files)
- Responsive HTML design
- Print-friendly layout
- Professional styling

### 4. **Robust Tracking**
- IoU-based vehicle matching
- Handles occlusions
- Prevents false duplicates
- Automatic cleanup

## 🐛 Troubleshooting

### Issue: OCR not working
**Solution**: EasyOCR requires internet for first-time model download. Ensure stable connection.

### Issue: Video processing slow
**Solution**: 
- Reduce video resolution
- Increase frame skip (modify code)
- Use GPU if available (change `device='cpu'` to `device='cuda'`)

### Issue: Model not found
**Solution**: Update model path in sidebar or check the default path in code.

### Issue: Out of memory
**Solution**: 
- Process shorter videos
- Reduce batch size
- Close other applications

## 📝 Example Workflow

### Complete Violation Detection Process:

1. **Upload Video**: `traffic_recording.mp4`
2. **System Processes**:
   - Frame 45: Detects Bike #1 without helmet → Logs violation
   - Frame 46-75: Tracks Bike #1 → No new violation (already logged)
   - Frame 120: Detects Bike #2 without helmet → Logs violation
   - Frame 121-150: Tracks Bike #2 → No new violation
3. **Result**: 2 unique violations reported
4. **Report Contains**:
   - Violation #1: Bike #1, Frame 45, Plate "ABC-1234"
   - Violation #2: Bike #2, Frame 120, Plate "XYZ-5678"

## 🌟 Benefits

- ✅ **Automated Detection**: No manual monitoring needed
- ✅ **Evidence Collection**: High-quality images and data
- ✅ **Accurate Reports**: No duplicate entries
- ✅ **Easy to Use**: Simple web interface
- ✅ **Exportable**: HTML reports for record-keeping
- ✅ **Scalable**: Process multiple videos

## 📧 Support

For issues or questions:
1. Check troubleshooting section
2. Verify model and dependencies installed
3. Review error messages in Streamlit interface

## 🔄 Future Enhancements

Potential improvements:
- PDF report generation
- Database integration
- Multi-camera support
- Real-time streaming
- Email notifications
- Fine amount calculation

---

**Created by**: Traffic Safety AI Team  
**Version**: 1.0  
**Last Updated**: October 2025  
**License**: MIT

🚦 Stay Safe! Drive Responsibly! 🏍️🪖
