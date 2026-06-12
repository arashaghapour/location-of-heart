# Heart Localization from 3D CT Scans using MONAI

## Project Overview

This project is designed to **localize the heart region from 3D CT scan images**. It leverages **MONAI** (Medical Open Network for AI), a trusted framework specifically built for medical imaging deep learning models. The segmentation backbone is **U-Net**, widely recognized as a state-of-the-art architecture for medical image segmentation tasks.

Since the input data is **3D volumetric**, various transformations (intensity normalization, spatial resizing, cropping, and augmentation) are applied to convert raw DICOM/NIfTI data into trainable numerical matrices. After training, the model can accurately localize the heart region in new CT volumes.

## Model & Methodology Highlights

- **Framework**: MONAI
- **Architecture**: 3D U-Net
- **Input Type**: 3D CT volumes (NIfTI or DICOM)
- **Preprocessing**: 
  - Intensity clipping (Hounsfield units)
  - Resampling to isotropic spacing
  - Z-score normalization
- **Transformations**: Random rotation, scaling, flipping, and intensity shifts (all from MONAI's `Compose`)
- **Output**: Binary segmentation mask indicating heart location

## Execution Steps

### 1. Training the Model

To train the model from scratch, run the appropriate script based on your operating system:

#### On Windows:
```cmd
train_model_windows.bat
```

#### On Linux:
```bash
# First, grant execution permissions to the script
chmod +x train_model_linux.sh
# Then run the training script
./train_model_linux.sh
```
Note for Linux users: The chmod +x command is required to allow execution of the script. The same applies to any other .sh scripts (e.g., run_inference.sh).

Note for Windows users: Ensure Python is properly installed and added to your system PATH before running the batch file.

### 2. Running Inference (Heart Localization on New Images)
To localize the heart on a new CT scan:

#### On Windows:
```cmd
run_inference_windows.bat --input path/to/ct_scan.nii.gz
```
#### On Linux:
```bash
chmod +x run_inference.sh
./run_inference.sh --input path/to/ct_scan.nii.gz
```
### 3. Prerequisites
- Python 3.8 or higher

- CUDA-capable GPU (recommended, but CPU is possible for inference)

-Required libraries: MONAI, PyTorch, NiBabel, SimpleITK, Matplotlib

Install dependencies:

```bash
pip install -r requirements.txt
```
### 4. Expected Output
After successful inference, the output includes:

- A 3D segmentation mask (NIfTI format) showing the localized  - heart region

- Optional: Overlay visualization of CT scan with heart mask

### Performance
The trained model achieves high accuracy in heart localization from 3D CT scans, making it suitable for clinical preprocessing pipelines, radiation therapy planning, and cardiac analysis workflows.