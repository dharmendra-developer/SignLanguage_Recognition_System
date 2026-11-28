# 🤟 SignVoice AI --- Sign Language Recognition System

> **An AI-powered web application that recognizes hand gestures and
> helps convert sign language into text and speech.**

**Developed by
[DHARMENDRA_DEVELOPER](https://github.com/dharmendra-developer)**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Backend-Flask-black?logo=flask)](https://flask.palletsprojects.com/)
[![MediaPipe](https://img.shields.io/badge/Computer%20Vision-MediaPipe-orange)](https://ai.google.dev/edge/mediapipe/solutions/guide)
[![Machine
Learning](https://img.shields.io/badge/ML-Random%20Forest-green)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-See%20Repository-lightgrey)](#license)

------------------------------------------------------------------------

## 📌 Project Overview

**SignVoice AI** is a web-based Sign Language Recognition System built
with Python, Flask, MediaPipe, and machine learning. It uses a webcam to
track hand landmarks and recognize trained hand gestures.

The application is designed as an accessibility-focused project to
explore how computer vision and machine learning can help reduce
communication barriers between sign-language users and people who do not
understand sign language.

The system includes gesture recognition, text display, speech features,
and tools for collecting and training custom gestures.

> **Important:** The model recognizes the gestures included in its
> training data. It is not a complete interpreter for every sign
> language, sentence, or regional variation.

## ✨ Key Features

-   🎥 **Live Hand Tracking:** Detects and tracks hand landmarks through
    a webcam using MediaPipe.
-   🤖 **Gesture Classification:** Uses a trained Random Forest model to
    classify supported gestures.
-   🔤 **Alphabet Recognition:** Supports training and recognition
    workflows for A--Z gestures.
-   📝 **Text Output:** Displays recognized gestures as text in the web
    interface.
-   🔊 **Text-to-Speech:** Uses the browser's speech synthesis
    capability to speak text.
-   🎙️ **Speech-to-Text:** Uses browser speech recognition where
    supported.
-   🧠 **Custom Gesture Training:** Collects gesture samples and trains
    a model for supported custom vocabulary.
-   🗃️ **SQLite Storage:** Stores collected gesture samples locally.
-   🌐 **Web Interface:** Flask backend with HTML, CSS, and JavaScript
    frontend.

## 🏗️ System Architecture

``` text
                 USER
                  |
                  v
           Web Application
                  |
                  v
             Webcam Feed
                  |
                  v
          MediaPipe Hand Tracking
                  |
                  v
          Hand Landmark Features
                  |
                  v
        Random Forest Classifier
                  |
                  v
          Recognized Gesture
                  |
            +-----+-----+
            |           |
            v           v
        Text Output  Speech Output
            ^
            |
      Speech-to-Text
```

## 🔄 How It Works

1.  The user opens the web application and grants camera permission.
2.  The browser captures live video from the webcam.
3.  MediaPipe detects the hand and extracts landmark coordinates.
4.  The application prepares the landmark data for prediction.
5.  The trained Random Forest classifier predicts a supported gesture.
6.  The recognized label is displayed as text.
7.  The browser can speak text using its speech synthesis feature.
8.  Where supported by the browser, speech recognition can convert
    spoken input into text.

## 🛠️ Technology Stack

  Category                  Technology
  ------------------------- --------------------------------
  Programming Language      Python
  Backend                   Flask
  Hand Tracking             MediaPipe Tasks Vision
  Machine Learning          Scikit-learn --- Random Forest
  Numerical Processing      NumPy
  Model Serialization       Joblib
  Database                  SQLite
  Frontend                  HTML, CSS, JavaScript
  Text-to-Speech            Web Speech API
  Speech-to-Text            Web Speech API
  Development Environment   VS Code
  Version Control           Git and GitHub

## 📂 Project Structure

The repository contains the Flask application, frontend assets,
model/data artifacts, and setup scripts. The following is a guide to the
main project areas; filenames may vary as the project evolves.

``` text
SignLanguage_Recognition_System/
│
├── app.py                    # Flask application and routes
├── requirements.txt          # Python dependencies
├── templates/
│   └── index.html            # Main web interface
├── static/
│   ├── css/                  # Stylesheets
│   ├── js/                   # Browser-side logic
│   └── ...                   # Other static assets
├── artifacts/
│   └── gesture_model.joblib  # Trained gesture model (if included)
├── signvoice.db              # SQLite gesture-sample database (if included)
├── setup_windows.bat         # Windows setup helper (if included)
├── start_signvoice.bat       # Windows launch helper (if included)
└── README.md
```

## ⚙️ Installation & Setup

### Prerequisites

-   Windows, macOS, or Linux
-   Python version supported by the project's dependencies (Python 3.10+
    recommended)
-   A working webcam
-   A modern browser with camera access
-   VS Code (recommended)

### 1. Clone the Repository

``` bash
git clone https://github.com/dharmendra-developer/SignLanguage_Recognition_System.git
```

### 2. Open the Project Folder

``` bash
cd SignLanguage_Recognition_System
```

### 3. Create a Virtual Environment

**Windows PowerShell:**

``` powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

``` bat
.venv\Scripts\activate.bat
```

**macOS / Linux:**

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install Dependencies

``` bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If MediaPipe or another dependency fails to install, check the Python
version and the package's platform compatibility.

## ▶️ Run the Application

Start the Flask application using the entry-point file included in the
repository. For the standard `app.py` entry point:

``` bash
python app.py
```

Open the local address printed in the terminal. A common Flask
development address is:

``` text
http://127.0.0.1:5000/
```

If the repository's Windows batch launcher is available, it can also be
used to set up or start the application.

> Keep the terminal running while using the application. Allow camera
> access when the browser asks for permission.

## 🧠 Gesture Data Collection & Model Training

SignVoice includes a workflow for collecting examples and training a
gesture classifier.

### Alphabet Gesture Training

The project supports a workflow for collecting and training A--Z
alphabet gestures. Recognition quality depends on the consistency and
variety of the examples collected.

### Custom Vocabulary Training

The custom vocabulary workflow captures a sequence of frames for a
gesture (the project interface uses a 40-frame capture workflow) and
stores samples for model training.

**Recommended data collection practices:**

-   Use clear, well-lit surroundings.
-   Keep the hand visible inside the camera frame.
-   Collect multiple examples for each gesture.
-   Vary hand position and distance moderately.
-   Avoid collecting several different gestures under the same label.
-   Test the model with examples that were not used for training.

### Model Training

The collected landmark samples are used to train a Random Forest
classifier. The trained model is serialized using Joblib for later
prediction.

Model performance should be measured on held-out test data. Do not
report an accuracy percentage unless it has been measured and
documented.

## 🗃️ Database

The application uses SQLite for local storage of gesture samples.

The database is intended to support the custom gesture data collection
and training workflow. Keep a backup before resetting or replacing
training data.

Do not commit private user data or sensitive recordings to a public
repository.

## 🔊 Speech Features

### Text-to-Speech

The frontend uses the browser's speech synthesis capability to read text
aloud. Available voices and language support depend on the browser and
operating system.

### Speech-to-Text

The frontend can use browser speech recognition where supported. Browser
compatibility, microphone permission, language availability, and network
requirements may affect this feature.

## 🔐 Privacy & Security

-   Camera and microphone access should be granted only with user
    permission.
-   Explain clearly when the application is capturing camera or
    microphone input.
-   Do not store recordings unless necessary and clearly disclosed.
-   Do not publish private datasets or user information.
-   Keep secrets and credentials out of source code.
-   Use HTTPS when deploying camera-enabled web applications outside
    localhost.
-   Review the contents of the SQLite database before publishing it.

## ⚠️ Limitations

-   Recognition is limited to gestures represented in the trained
    dataset.
-   A landmark classifier does not automatically understand every sign
    language.
-   Similar hand shapes may be confused.
-   Lighting, camera quality, occlusion, and hand position can affect
    detection.
-   Continuous sentence-level sign recognition requires additional
    temporal modelling and language processing.
-   Browser speech features vary across browsers and devices.
-   The system should be treated as an academic prototype, not a
    certified translation or accessibility service.

## 🚀 Future Enhancements

-   Support for a larger and more diverse gesture dataset.
-   Continuous sign and sentence recognition.
-   Improved temporal gesture modelling.
-   Better support for Indian Sign Language (ISL), with an appropriately
    sourced dataset.
-   Multiple-hand and body-pose recognition.
-   More language and voice options.
-   Mobile-friendly interface and application.
-   Model evaluation dashboard with precision, recall, F1-score, and
    confusion matrix.
-   User accounts and secure dataset management.
-   Deployment with HTTPS and production-grade server configuration.

## 🧪 Testing Checklist

-   [ ] Flask application starts successfully.
-   [ ] Main page loads in the browser.
-   [ ] Webcam permission and video feed work.
-   [ ] MediaPipe detects hand landmarks.
-   [ ] Supported gestures produce predictions.
-   [ ] Recognized text appears correctly.
-   [ ] Text-to-speech works in a supported browser.
-   [ ] Speech-to-text works where browser support is available.
-   [ ] Gesture samples can be collected.
-   [ ] Model training completes successfully.
-   [ ] Newly trained model can be loaded for recognition.
-   [ ] SQLite data is handled as expected.

## 🎓 Academic Project Information

  Field                  Details
  ---------------------- ---------------------------------------------------
  Project Name           SignVoice AI --- Sign Language Recognition System
  Project Domain         Artificial Intelligence and Machine Learning
  Subdomain              Computer Vision
  Project Type           Academic / Web Application
  Programming Language   Python
  Backend                Flask
  ML Algorithm           Random Forest
  Hand Tracking          MediaPipe
  Database               SQLite
  Developer              Dharmendra Kumar Singh
  Institute              Government Polytechnic Jagannathpur, Jharkhand

## 👨‍💻 Developer

**Dharmendra Kumar Singh**\
Python Developer \| AI & Machine Learning Enthusiast

-   **GitHub:**
    [dharmendra-developer](https://github.com/dharmendra-developer)
-   **Project Repository:**
    [SignLanguage_Recognition_System](https://github.com/dharmendra-developer/SignLanguage_Recognition_System)
-   **Instagram:**
    [@dharmendra_developer](https://www.instagram.com/dharmendra_developer/)

## 🤝 Contributing

Contributions and suggestions are welcome.

1.  Fork the repository.
2.  Create a feature branch.
3.  Make and test your changes.
4.  Commit and push your changes.
5.  Open a Pull Request describing your contribution.

## 📄 License

Add a `LICENSE` file to the repository to specify how the project may be
used, modified, and distributed. Until a license is added, no additional
permissions should be assumed.

## ⭐ Support

If you find this project useful, consider giving the repository a star,
sharing it with other developers, or contributing improvements.

------------------------------------------------------------------------

```{=html}
<p align="center">
```
**🤟 Building technology for more accessible communication.**

**Developed with ❤️ by DHARMENDRA_DEVELOPER**

```{=html}
</p>
```
