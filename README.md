# Cataract Detection Flask App

This project is a web application for cataract classification using deep learning (InceptionV3) and Grad-CAM visual explanations. It provides user authentication, image upload, and prediction features.

## Features
- User registration and login
- Upload eye images for cataract classification (immature, mature, normal)
- Grad-CAM heatmap explanations
- Profile management

## Setup & Run (Windows PowerShell)
1. Clone the repository and enter the project directory:
   ```powershell
   git clone https://github.com/<your-username>/<repo-name>.git
   cd Cataract-Detection/Project
   ```
2. Create and activate a virtual environment:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
3. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
4. Place the model file `cataract_classification_inceptionV3_upadated.h5` in the `model/` directory.
5. Run the app:
   ```powershell
   python app.py
   ```
6. Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

## Notes
- The app creates a local SQLite database (`database.db`) on first run.
- Uploaded images and Grad-CAM results are stored in `static/uploads/` and `static/explanations/`.
- The model file (`*.h5`) is large and excluded from git by `.gitignore`. Use [Git LFS](https://git-lfs.github.com/) if you want to version large files.

## Optional Improvements
- Add a `Dockerfile` for containerized deployment
- Set up GitHub Actions for CI/CD
- Use environment variables for secrets in production

---

Feel free to open issues or contribute!
