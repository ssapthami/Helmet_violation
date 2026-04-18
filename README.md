# 🚦 Traffic Violation Detection System

AI-powered traffic monitoring system that detects motorcyclists without helmets, extracts license plates, and generates violation reports with duplicate prevention.

![Python](https://img.shields.io/badge/Python-3.10-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-green.svg)

## 🌟 Features

### 🎯 Real-Time Detection
- **Helmet Detection**: Identifies motorcyclists wearing or not wearing helmets
- **License Plate Recognition**: Extracts number plates using OCR (EasyOCR)
- **Live Video Processing**: Frame-by-frame analysis with visual feedback
- **Smart Tracking**: Prevents duplicate violations using IoU-based tracking

### 📊 Violation Reporting
- **Detailed Reports**: HTML/PDF reports with captured images
- **Number Plate Data**: OCR-extracted plate numbers with confidence scores
- **Timestamps**: Precise time and frame information
- **Visual Evidence**: Clear annotated images in reports

### 🎨 Interactive UI
- **Image Upload**: Process single traffic images
- **Video Upload**: Process full traffic videos
- **Live Preview**: Real-time detection visualization
- **Statistics Dashboard**: Comprehensive detection metrics

## 🚀 Quick Start

### Local Installation

1. **Clone the repository**
```bash
git clone <your-repo-url>
cd Helmet-Detection
```

2. **Create virtual environment**
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
# or
source .venv/bin/activate  # Linux/Mac
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Run the application**
```bash
streamlit run streamlit_violation_app.py
```

5. **Access the app**
Open your browser at `http://localhost:8501`

## 📦 Requirements

- Python 3.10+
- Streamlit
- YOLOv8 (Ultralytics)
- OpenCV
- EasyOCR
- PyTorch
- NumPy, Pandas, Pillow

See `requirements.txt` for complete list.

## 🔧 Configuration

### Model Setup
Place your trained YOLOv8 model at:
```
runs/detect/helmet_detection/weights/best.pt
```

Or update the path in the sidebar when running the app.

### Detection Confidence
Adjust confidence threshold (0.1 - 1.0) in the sidebar to fine-tune detection sensitivity.

## 📱 Usage

### Image Processing
1. Select "Image" mode
2. Upload traffic image (JPG, PNG)
3. View detection results
4. Download violation report if violations found

### Video Processing
1. Select "Video" mode
2. Upload traffic video (MP4, AVI, MOV)
3. Watch live processing with annotations
4. Review detected violations
5. Download processed video and report

## 🎯 Detection Classes

The system detects three classes:
- **Helmet**: Protective headgear
- **Motorcyclist**: Person on motorcycle/bike
- **License Plate**: Vehicle registration plate

### Violation Logic
A violation occurs when:
- Motorcyclist detected **WITHOUT** overlapping helmet
- Ensures accurate person-helmet association

## 📊 Features in Detail

### Duplicate Prevention
- **IoU Tracking**: Tracks vehicles across frames
- **Unique IDs**: Each vehicle gets a unique identifier
- **Smart Logging**: Violations logged only once per vehicle
- **Configurable Threshold**: Adjust tracking sensitivity

### OCR Enhancement
- **Preprocessing**: Image enhancement for better accuracy
- **Multi-language Support**: EasyOCR with English
- **Confidence Scoring**: OCR reliability metrics
- **Error Handling**: Graceful fallback for unreadable plates

### Report Generation
- **HTML Reports**: Professional formatted reports
- **Embedded Images**: High-quality violation captures
- **Plate Closeups**: Zoomed license plate images
- **Metadata**: Timestamps, IDs, confidence scores

## 🌐 Deployment

### Streamlit Cloud

1. Push repository to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Deploy from your repository
4. Set main file: `streamlit_violation_app.py`

See [STREAMLIT_DEPLOYMENT.md](STREAMLIT_DEPLOYMENT.md) for detailed instructions.

### Important Notes
- ⚠️ Model file size may require Git LFS
- ⚠️ Free tier has resource limitations
- ⚠️ OCR downloads models on first run

## 📁 Project Structure

```
Helmet Detection/
├── streamlit_violation_app.py    # Main application
├── requirements.txt               # Python dependencies
├── packages.txt                   # System dependencies
├── runtime.txt                    # Python version
├── .streamlit/
│   └── config.toml               # Streamlit config
├── runs/detect/helmet_detection/
│   └── weights/
│       └── best.pt               # YOLOv8 model
├── dataset/                      # Training dataset
└── exported_models/              # Model exports
```

## 🎓 Model Training

The system uses YOLOv8 trained on helmet detection dataset:
- **Classes**: helmet, license_plate, motorcyclist
- **Dataset**: Roboflow annotated images
- **Architecture**: YOLOv8n (nano)

To train your own model, see `helmet_detection_yolov8.ipynb`

## 🐛 Troubleshooting

### Common Issues

**"Model not found"**
- Check model path in sidebar
- Ensure `best.pt` exists in correct location

**"Out of memory"**
- Reduce video resolution
- Process shorter clips
- Lower detection confidence

**"OCR not working"**
- First run downloads language models
- Requires ~500MB additional space
- May take 2-3 minutes on first run

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create feature branch
3. Commit changes
4. Push to branch
5. Open pull request

## 📄 License

This project is for educational and research purposes.

## 🙏 Acknowledgments

- **Ultralytics YOLOv8**: Object detection framework
- **Roboflow**: Dataset hosting and annotation
- **Streamlit**: Interactive web framework
- **EasyOCR**: OCR library

## 📧 Contact

For questions or support, please open an issue on GitHub.

---

**⚠️ Disclaimer**: This system is for educational purposes. Ensure compliance with local privacy and traffic laws when deploying in production.
