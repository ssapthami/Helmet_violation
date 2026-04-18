# Streamlit Deployment Guide

## 🚀 Deploy to Streamlit Cloud

### Prerequisites
1. GitHub account
2. Your model file (`best.pt`) 
3. This repository pushed to GitHub

### Deployment Steps

#### 1. Prepare Your Repository

Make sure these files are in your repository:
- ✅ `streamlit_violation_app.py` - Main application
- ✅ `requirements.txt` - Python dependencies
- ✅ `runtime.txt` - Python version specification
- ✅ `.streamlit/config.toml` - Streamlit configuration
- ✅ Model file in path: `runs/detect/helmet_detection/weights/best.pt`

#### 2. Push to GitHub

```bash
git init
git add .
git commit -m "Initial commit - Traffic Violation Detection System"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
git push -u origin main
```

#### 3. Deploy on Streamlit Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Sign in with GitHub
3. Click "New app"
4. Select:
   - **Repository:** Your repository
   - **Branch:** main
   - **Main file path:** `streamlit_violation_app.py`
5. Click "Deploy!"

#### 4. Update Model Path (if needed)

If your model is in a different location, update line 658 in `streamlit_violation_app.py`:

```python
model_path = st.sidebar.text_input(
    "Model Path",
    value="runs/detect/helmet_detection/weights/best.pt"  # Update this path
)
```

### Important Notes

⚠️ **Model File Size:**
- Streamlit Cloud has storage limits
- If your model file is large (>100MB), consider:
  - Using Git LFS (Large File Storage)
  - Hosting the model elsewhere and downloading it at startup
  - Using a smaller model variant

⚠️ **Resource Limitations:**
- Free tier has limited CPU/RAM
- Video processing may be slower
- Consider processing smaller video clips or lower resolution

⚠️ **OCR Performance:**
- EasyOCR downloads language models on first run
- This may take time on first deployment
- Subsequent runs will be faster

### Alternative: Download Model at Runtime

Add this function to download model if not present:

```python
import urllib.request

def download_model():
    model_url = "YOUR_MODEL_URL"  # Host your model on Google Drive, Dropbox, etc.
    model_path = "best.pt"
    
    if not os.path.exists(model_path):
        with st.spinner("Downloading model..."):
            urllib.request.urlretrieve(model_url, model_path)
    
    return model_path
```

### Testing Locally Before Deployment

```bash
# Activate virtual environment
.\.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run app
streamlit run streamlit_violation_app.py
```

### Troubleshooting

**Problem:** App crashes on startup
- Check logs in Streamlit Cloud dashboard
- Verify all dependencies in requirements.txt
- Check model path is correct

**Problem:** Out of memory
- Reduce video resolution
- Process fewer frames
- Use smaller batch sizes

**Problem:** OCR not working
- EasyOCR requires significant memory
- May need to upgrade to paid tier
- Or disable OCR for free deployment

### Environment Variables (Optional)

If you need to set secrets:
1. Go to app settings in Streamlit Cloud
2. Click "Secrets"
3. Add your secrets in TOML format:

```toml
[model]
path = "path/to/model.pt"

[settings]
confidence = 0.3
```

Access in code:
```python
import streamlit as st
model_path = st.secrets["model"]["path"]
```

## 📝 Deployment Checklist

- [ ] All files committed to GitHub
- [ ] Model file accessible
- [ ] requirements.txt complete
- [ ] Tested locally
- [ ] App deployed to Streamlit Cloud
- [ ] Live URL working

## 🆘 Support

For issues:
- Streamlit docs: https://docs.streamlit.io
- Community forum: https://discuss.streamlit.io
