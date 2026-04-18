"""
Helmet Detection API
FastAPI backend for helmet detection service
Author: RK suvarna
Date: October 8, 2025
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel
from typing import List, Optional
from ultralytics import YOLO
import cv2
import numpy as np
from datetime import datetime
import os
import uuid
import shutil
from pathlib import Path

# Initialize FastAPI app
app = FastAPI(
    title="Helmet Detection API",
    description="AI-powered helmet detection for traffic violation prevention",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Change to specific origins in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model
MODEL_PATH = "exported_models/best.onnx"
model = YOLO(MODEL_PATH)

# Create directories
UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Pydantic models
class Detection(BaseModel):
    class_name: str
    confidence: float
    bbox: List[float]

class DetectionResponse(BaseModel):
    success: bool
    violation: bool
    detections: List[Detection]
    total_objects: int
    timestamp: str
    processing_time: float

class VideoProcessingResponse(BaseModel):
    success: bool
    job_id: str
    message: str

class HealthResponse(BaseModel):
    status: str
    model: str
    version: str
    timestamp: str

# Helper functions
def process_image(image_bytes: bytes, conf: float = 0.3, iou: float = 0.45):
    """Process image and return detections"""
    # Decode image
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        raise ValueError("Invalid image format")
    
    # Run detection
    start_time = datetime.now()
    results = model.predict(img, conf=conf, iou=iou, verbose=False)
    processing_time = (datetime.now() - start_time).total_seconds()
    
    # Parse results
    detections = []
    has_motorcyclist = False
    has_helmet = False
    
    for r in results:
        for box in r.boxes:
            class_id = int(box.cls[0])
            class_name = r.names[class_id]
            confidence = float(box.conf[0])
            bbox = box.xyxy[0].tolist()
            
            detections.append(Detection(
                class_name=class_name,
                confidence=confidence,
                bbox=bbox
            ))
            
            if class_name == 'motorcyclist':
                has_motorcyclist = True
            elif class_name == 'helmet':
                has_helmet = True
    
    # Determine violation
    violation = has_motorcyclist and not has_helmet
    
    return {
        'success': True,
        'violation': violation,
        'detections': detections,
        'total_objects': len(detections),
        'timestamp': datetime.now().isoformat(),
        'processing_time': processing_time
    }

def save_annotated_image(image_bytes: bytes, output_path: str, conf: float = 0.3):
    """Save annotated image"""
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    results = model.predict(img, conf=conf, verbose=False)
    annotated = results[0].plot()
    
    cv2.imwrite(output_path, annotated)
    return output_path

# API Routes
@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint - Health check"""
    return {
        "status": "healthy",
        "model": "helmet-detection-yolov8n",
        "version": "1.0.0",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model": "helmet-detection-yolov8n",
        "version": "1.0.0",
        "timestamp": datetime.now().isoformat()
    }

@app.post("/api/v1/detect/image", response_model=DetectionResponse)
async def detect_image(
    file: UploadFile = File(...),
    conf: float = 0.3,
    iou: float = 0.45
):
    """
    Detect helmets in uploaded image
    
    - **file**: Image file (JPG, PNG)
    - **conf**: Confidence threshold (0.0-1.0)
    - **iou**: IOU threshold (0.0-1.0)
    """
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read file
        contents = await file.read()
        
        # Process image
        result = process_image(contents, conf, iou)
        
        return result
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.post("/api/v1/detect/image/annotated")
async def detect_image_annotated(
    file: UploadFile = File(...),
    conf: float = 0.3
):
    """
    Detect helmets and return annotated image
    
    - **file**: Image file (JPG, PNG)
    - **conf**: Confidence threshold (0.0-1.0)
    """
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read file
        contents = await file.read()
        
        # Generate unique filename
        output_filename = f"{uuid.uuid4()}.jpg"
        output_path = OUTPUT_DIR / output_filename
        
        # Save annotated image
        save_annotated_image(contents, str(output_path), conf)
        
        # Return file
        return FileResponse(
            output_path,
            media_type="image/jpeg",
            filename=f"detected_{output_filename}"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.post("/api/v1/detect/video", response_model=VideoProcessingResponse)
async def detect_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    conf: float = 0.3
):
    """
    Process video for helmet detection (async)
    
    - **file**: Video file (MP4, AVI, MOV)
    - **conf**: Confidence threshold (0.0-1.0)
    """
    try:
        # Validate file type
        if not file.content_type.startswith('video/'):
            raise HTTPException(status_code=400, detail="File must be a video")
        
        # Generate job ID
        job_id = str(uuid.uuid4())
        
        # Save uploaded video
        video_path = UPLOAD_DIR / f"{job_id}.mp4"
        with open(video_path, 'wb') as f:
            shutil.copyfileobj(file.file, f)
        
        # Process video in background
        background_tasks.add_task(process_video_task, str(video_path), job_id, conf)
        
        return {
            "success": True,
            "job_id": job_id,
            "message": "Video processing started. Use job_id to check status."
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

def process_video_task(video_path: str, job_id: str, conf: float):
    """Background task to process video"""
    try:
        # Run detection
        results = model.predict(
            video_path,
            conf=conf,
            save=True,
            project=str(OUTPUT_DIR),
            name=job_id,
            verbose=False
        )
        
        # Save job status
        status_file = OUTPUT_DIR / f"{job_id}_status.txt"
        status_file.write_text("completed")
        
    except Exception as e:
        # Save error status
        status_file = OUTPUT_DIR / f"{job_id}_status.txt"
        status_file.write_text(f"error: {str(e)}")

@app.get("/api/v1/job/{job_id}")
async def get_job_status(job_id: str):
    """
    Get video processing job status
    
    - **job_id**: Job ID from video upload
    """
    status_file = OUTPUT_DIR / f"{job_id}_status.txt"
    
    if not status_file.exists():
        return {
            "job_id": job_id,
            "status": "processing",
            "message": "Video is being processed"
        }
    
    status = status_file.read_text()
    
    if status == "completed":
        # Find output video
        output_dir = OUTPUT_DIR / job_id
        if output_dir.exists():
            video_files = list(output_dir.glob("*.avi")) + list(output_dir.glob("*.mp4"))
            if video_files:
                return {
                    "job_id": job_id,
                    "status": "completed",
                    "message": "Processing complete",
                    "download_url": f"/api/v1/download/{job_id}"
                }
    
    return {
        "job_id": job_id,
        "status": "error",
        "message": status
    }

@app.get("/api/v1/download/{job_id}")
async def download_result(job_id: str):
    """
    Download processed video
    
    - **job_id**: Job ID from video upload
    """
    output_dir = OUTPUT_DIR / job_id
    
    if not output_dir.exists():
        raise HTTPException(status_code=404, detail="Job not found")
    
    video_files = list(output_dir.glob("*.avi")) + list(output_dir.glob("*.mp4"))
    
    if not video_files:
        raise HTTPException(status_code=404, detail="Processed video not found")
    
    return FileResponse(
        video_files[0],
        media_type="video/mp4",
        filename=f"detected_{job_id}.mp4"
    )

@app.get("/api/v1/stats")
async def get_stats():
    """Get API usage statistics"""
    upload_count = len(list(UPLOAD_DIR.glob("*")))
    output_count = len(list(OUTPUT_DIR.glob("*")))
    
    return {
        "total_uploads": upload_count,
        "total_processed": output_count,
        "model_info": {
            "name": "YOLOv8n",
            "accuracy": "93.62% mAP50",
            "classes": ["helmet", "license_plate", "motorcyclist"]
        }
    }

# Error handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
    return JSONResponse(
        status_code=404,
        content={"error": "Not found", "detail": "The requested resource was not found"}
    )

@app.exception_handler(500)
async def internal_error_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": "An unexpected error occurred"}
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
