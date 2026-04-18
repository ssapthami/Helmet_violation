"""
Export YOLOv8 Model to Multiple Formats
This script exports the trained helmet detection model to various formats
for deployment on different platforms.
"""

import os
from ultralytics import YOLO

# Paths
BEST_MODEL = r"s:\Helmet Detection\runs\detect\helmet_detection\weights\best.pt"
EXPORT_DIR = r"s:\Helmet Detection\exported_models"

# Create export directory
os.makedirs(EXPORT_DIR, exist_ok=True)

# Load the best trained model
print("=" * 70)
print("LOADING MODEL")
print("=" * 70)
model = YOLO(BEST_MODEL)
print(f"✅ Loaded model from: {BEST_MODEL}\n")

# Export configurations
exports = []

# 1. ONNX - Cross-platform deployment
print("=" * 70)
print("EXPORTING TO ONNX FORMAT")
print("=" * 70)
try:
    onnx_path = model.export(format='onnx', dynamic=True, simplify=True)
    exports.append(("ONNX", onnx_path, "✅ SUCCESS"))
    print(f"✅ ONNX exported: {onnx_path}\n")
except Exception as e:
    exports.append(("ONNX", None, f"❌ FAILED: {str(e)}"))
    print(f"❌ ONNX export failed: {e}\n")

# 2. TorchScript - PyTorch deployment
print("=" * 70)
print("EXPORTING TO TORCHSCRIPT FORMAT")
print("=" * 70)
try:
    torchscript_path = model.export(format='torchscript')
    exports.append(("TorchScript", torchscript_path, "✅ SUCCESS"))
    print(f"✅ TorchScript exported: {torchscript_path}\n")
except Exception as e:
    exports.append(("TorchScript", None, f"❌ FAILED: {str(e)}"))
    print(f"❌ TorchScript export failed: {e}\n")

# 3. OpenVINO - Intel hardware optimization
print("=" * 70)
print("EXPORTING TO OPENVINO FORMAT")
print("=" * 70)
try:
    openvino_path = model.export(format='openvino')
    exports.append(("OpenVINO", openvino_path, "✅ SUCCESS"))
    print(f"✅ OpenVINO exported: {openvino_path}\n")
except Exception as e:
    exports.append(("OpenVINO", None, f"❌ FAILED: {str(e)}"))
    print(f"❌ OpenVINO export failed: {e}\n")

# 4. TensorFlow SavedModel
print("=" * 70)
print("EXPORTING TO TENSORFLOW SAVEDMODEL FORMAT")
print("=" * 70)
try:
    tf_path = model.export(format='saved_model')
    exports.append(("TensorFlow SavedModel", tf_path, "✅ SUCCESS"))
    print(f"✅ TensorFlow SavedModel exported: {tf_path}\n")
except Exception as e:
    exports.append(("TensorFlow SavedModel", None, f"❌ FAILED: {str(e)}"))
    print(f"❌ TensorFlow SavedModel export failed: {e}\n")

# 5. TensorFlow Lite - Mobile/Edge devices
print("=" * 70)
print("EXPORTING TO TFLITE FORMAT")
print("=" * 70)
try:
    tflite_path = model.export(format='tflite')
    exports.append(("TFLite", tflite_path, "✅ SUCCESS"))
    print(f"✅ TFLite exported: {tflite_path}\n")
except Exception as e:
    exports.append(("TFLite", None, f"❌ FAILED: {str(e)}"))
    print(f"❌ TFLite export failed: {e}\n")

# 6. TensorFlow.js - Web deployment
print("=" * 70)
print("EXPORTING TO TENSORFLOW.JS FORMAT")
print("=" * 70)
try:
    tfjs_path = model.export(format='tfjs')
    exports.append(("TensorFlow.js", tfjs_path, "✅ SUCCESS"))
    print(f"✅ TensorFlow.js exported: {tfjs_path}\n")
except Exception as e:
    exports.append(("TensorFlow.js", None, f"❌ FAILED: {str(e)}"))
    print(f"❌ TensorFlow.js export failed: {e}\n")

# Copy original PyTorch model
import shutil
try:
    best_pt_dest = os.path.join(EXPORT_DIR, "best.pt")
    if not os.path.exists(best_pt_dest):
        shutil.copy(BEST_MODEL, best_pt_dest)
    exports.append(("PyTorch", best_pt_dest, "✅ SUCCESS"))
    print(f"✅ PyTorch model copied to: {best_pt_dest}\n")
except Exception as e:
    exports.append(("PyTorch", None, f"❌ FAILED: {str(e)}"))
    print(f"❌ PyTorch copy failed: {e}\n")

# Print summary
print("\n" + "=" * 70)
print("EXPORT SUMMARY")
print("=" * 70)
print(f"\n{'Format':<25} {'Status':<15} {'Location'}")
print("-" * 70)
for format_name, path, status in exports:
    if "SUCCESS" in status:
        print(f"{format_name:<25} {status:<15} {path if path else 'N/A'}")
    else:
        print(f"{format_name:<25} ❌ FAILED")

print("\n" + "=" * 70)
print("EXPORT COMPLETE!")
print("=" * 70)

# Count successful exports
successful = sum(1 for _, _, status in exports if "SUCCESS" in status)
print(f"\n✅ Successfully exported: {successful}/{len(exports)} formats")
print(f"📁 Export directory: {EXPORT_DIR}")
print("\n" + "=" * 70)
