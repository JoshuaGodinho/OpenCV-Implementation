# PlateVision

**Automatic Number Plate Recognition (OpenCV)**

A computer vision pipeline that finds a car's license plate in a photo and reads its characters with OCR.

## Business problem
Parking lots, toll booths, gated communities and traffic enforcement still rely heavily on people reading plates by hand. That's slow, error-prone and expensive, and it doesn't scale to thousands of vehicles a day.

## The problem
Given an image of a car, automatically:
1. locate the license plate,
2. crop it out of the image,
3. turn the plate into text that a system can store or search.

## The solution
A classic OpenCV pipeline in a Jupyter notebook (`automatic_number_localization.ipynb`):
1. **Preprocess:** convert to grayscale and apply a bilateral filter to remove noise while keeping edges sharp.
2. **Detect edges:** Canny edge detection.
3. **Find the plate:** find contours, keep the 10 largest, and pick the first one that approximates to a 4-sided polygon.
4. **Crop and read:** crop that region and run **Tesseract OCR** (`pytesseract`) to extract the plate text.

Sample images are in `images/`. The detected plate is saved as `plate.png`.

This work is part of my research on number plate recognition. See the [paper](https://joshuagodinho.github.io/AutomatedNumberPlateRecognition.pdf).

## Impact
- Automates vehicle entry and exit logging for parking and gated sites.
- Enables faster toll collection and traffic enforcement with less manual review.
- Lightweight enough to run on modest hardware, and a baseline for deep-learning detectors (CNNs) that handle harder angles and lighting.

## Tech stack
Python, OpenCV, NumPy, Matplotlib, Tesseract OCR (pytesseract), Jupyter

## How to run
```bash
pip install opencv-python numpy matplotlib pytesseract jupyter
# Install Tesseract OCR and update the tesseract_cmd path in the notebook if needed
jupyter notebook automatic_number_localization.ipynb
```
Change `path` in the notebook to try a different image from `images/`.
