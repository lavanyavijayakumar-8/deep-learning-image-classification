# VisionCNN — Deep Learning Based Multi-Category Image Classification Website

## 1. Project Introduction
VisionCNN is a full-stack web application built with **Python**, **Django**, and a **custom lightweight Convolutional Neural Network (CNN)** that classifies uploaded images across **5 main categories** and **23 subcategories**:

- **Plants:** Healthy Plant, Diseased Plant, Flower, Tree, Leaf
- **Animals:** Dog, Cat, Bird, Elephant, Horse
- **Waste:** Plastic, Paper, Metal, Glass, Organic Waste
- **Vehicles:** Car, Bus, Bike, Truck, Bicycle
- **Medical Images:** Chest X-ray, Normal Chest X-ray, Pneumonia Chest X-ray *(educational use only — not a medical diagnosis)*

## 2. Project Objectives
- Classify multi-domain images accurately using a compact custom CNN (`128×128` RGB input).
- Keep the complete project folder below **500 MB** and normal inference RAM usage below **500 MB**.
- Provide secure drag-and-drop image upload with strict format and size validation (`JPG`, `JPEG`, `PNG`, max `5 MB`).
- Persist classification history in SQLite (local) or PostgreSQL (production).

## 3. Technologies Used
- **Backend:** Python 3, Django 5, WhiteNoise
- **Deep Learning:** Custom Lightweight CNN (`PyTorch` CPU)
- **Image Processing:** Pillow, OpenCV Headless (`opencv-python-headless`), NumPy
- **Frontend:** HTML5, CSS3, JavaScript, Bootstrap 5 (Dark Theme)
- **Database:** SQLite (local development), PostgreSQL via `DATABASE_URL` (production)

## 4. Installation & Virtual Environment Setup
Create the virtual environment **outside** `image_classification/` (or keep it excluded from deployment) so the project folder stays lightweight:

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

cd image_classification
pip install -r requirements.txt
```

## 5. Dataset Organization
Place your labeled `JPG`, `JPEG`, or `PNG` images inside `dataset/` following this structure:

```text
dataset/
├── plants/
│   ├── healthy_plant/
│   ├── diseased_plant/
│   ├── flower/
│   ├── tree/
│   └── leaf/
├── animals/
│   ├── dog/
│   ├── cat/
│   ├── bird/
│   ├── elephant/
│   └── horse/
├── waste/
│   ├── plastic/
│   ├── paper/
│   ├── metal/
│   ├── glass/
│   └── organic_waste/
├── vehicles/
│   ├── car/
│   ├── bus/
│   ├── bike/
│   ├── truck/
│   └── bicycle/
└── medical_images/
    ├── chest_x_ray/
    ├── normal_chest_x_ray/
    └── pneumonia_chest_x_ray/
```

## 6. Training the CNN Model
Once your labeled dataset is ready, run:

```bash
python scripts/train_model.py --epochs 15 --batch-size 16
```

This saves compact trained weights (~1.2 MB) to `classifier/models_ai/cnn_weights.pth`.
> **Note:** If trained weights are missing, the website displays `"Model training is required before classification."` and never generates fake predictions.

## 7. Running the Django Server Locally
```bash
python manage.py migrate
python manage.py collectstatic --noinput
python manage.py runserver
```
Open `http://127.0.0.1:8000/` in your browser.

## 8. Memory & Project Size Verification
- **Check normal inference RAM usage:**
  ```bash
  python scripts/check_memory.py
  ```
- **Check total project and deployment package size:**
  ```bash
  python scripts/check_project_size.py
  ```

## 9. Vercel Deployment & Architecture Notes
`vercel.json`, `build.sh`, `wsgi.py` (`app`), and `WhiteNoise` are pre-configured, along with environment-based settings:
- `DJANGO_SECRET_KEY`
- `DJANGO_DEBUG=False`
- `DJANGO_ALLOWED_HOSTS`
- `DATABASE_URL` (external PostgreSQL, e.g., Neon or Supabase)

**Important Vercel Compatibility Limitation:**
While the project source code itself is well under 5 MB, installing `torch` + `opencv-python-headless` + `Django` in a serverless bundle exceeds Vercel's **250 MB unzipped Lambda size limit**. For production hosting with PyTorch CPU inference, deploy to a container/VM platform such as **Render**, **Railway**, **Fly.io**, or **AWS ECS/EC2**, and use external object storage (e.g., S3 / Cloudflare R2) for uploaded media instead of ephemeral local disk.

## 10. Known Limitations
- Classification accuracy depends on the quality and diversity of the user-provided labeled dataset.
- Medical X-ray classifications are for educational demonstration only and are not a clinical diagnosis.
