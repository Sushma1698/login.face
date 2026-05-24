# Face Login System (Python + Tkinter)

A minimal face login sample using Python, Tkinter, and OpenCV.

## Setup

1. Create a virtual environment (recommended):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

## Run

```powershell
python face_login.py
```

## How to use

1. Enter a username and password, then click `Register User`.
2. Enter the same username, click `Capture Face Samples` and follow the webcam prompts.
3. Click `Train Face Model` to build the recognizer.
4. Use `Login with Password` or `Login with Face`.

## Notes

- A webcam is required for face capture and login.
- Face training stores data in the `face_data` folder.
- If the camera cannot open, make sure it is connected and not used by another app.
