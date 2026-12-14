# SignVoice AI 🤟
### AI-Powered Hand Gesture Recognition & Speech Assistance System

**SignVoice AI** is a Flask-based web application prototype that uses MediaPipe and Machine Learning to recognize custom static hand gestures and convert them into Hindi/English text and speech.

The project aims to make communication easier between sign language users and non-sign language users through AI-powered hand gesture recognition and browser-based speech technology.

---

## 🚀 Key Features

- 🤟 **Hand Gesture Recognition:** Detects hand landmarks using MediaPipe.
- 🧠 **Machine Learning:** Uses a RandomForest classifier for custom gesture recognition.
- 📸 **Custom Dataset Collection:** Capture and store hand gesture samples using a webcam.
- 🔤 **A-Z Sign Alphabet:** Supports custom training for alphabet gestures.
- 🇮🇳 **Hindi & English Output:** Displays recognized gestures in Hindi or English.
- 🔊 **Text-to-Speech:** Converts recognized text into browser speech.
- 🎤 **Speech-to-Text:** Converts spoken Hindi and English into text.
- 💬 **Two-Way Conversation Prototype:** Combines gesture recognition and speech input.
- 📊 **Model Training:** Train a custom AI model using collected samples.
- ⚡ **REST API:** Provides endpoints for dataset management, model training and prediction.
- 💾 **SQLite Database:** Stores collected gesture samples.
- 📱 **Responsive Interface:** Supports desktop and mobile browser layouts.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend programming |
| Flask | Web application framework |
| MediaPipe | Hand landmark detection |
| OpenCV | Computer vision support |
| scikit-learn | Machine learning |
| RandomForest | Gesture classification |
| NumPy | Numerical operations |
| SQLite | Database management |
| HTML5 | Webpage structure |
| CSS3 | User interface design |
| JavaScript | Frontend functionality |
| Browser Speech API | Speech recognition and speech synthesis |

---

## 📋 System Requirements

- Python 3.10–3.12
- Google Chrome or Microsoft Edge
- Webcam
- Microphone (for speech recognition)
- Internet connection for initial MediaPipe browser library and landmark model loading
- Windows / Linux / macOS

---

## 📂 Project Structure

```text
SignVoice_Final_Year/
│
├── app.py
├── model.py
├── requirements.txt
│
├── setup_windows.bat
├── start_signvoice.bat
│
├── templates/
│   └── index.html
│
├── static/
│   ├── style.css
│   └── app.js
│
├── artifacts/
│   └── trained_model.pkl
│
├── signvoice.db
│
└── README.md
```

*Note: The database and trained model files are generated when the application runs and training is performed.*

---

## ⚙️ Installation & Setup

### Method 1: Automatic Windows Setup

1. Download or clone the project.
2. Extract the ZIP file.
3. Open the `SignVoice_Final_Year` folder.
4. Double-click `setup_windows.bat`.
5. Wait until the required dependencies are installed.
6. The application will open automatically in your browser.

For future use, double-click:

```text
start_signvoice.bat
```

**Important:** Keep the terminal window open while using SignVoice AI. Closing it stops the Flask server.

### Method 2: Manual Windows Setup

**Step 1: Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**Step 2: Open the project directory**

```bash
cd SignVoice_Final_Year
```

**Step 3: Create a virtual environment**

```bash
py -m venv venv
```

**Step 4: Activate the virtual environment**

```powershell
.\venv\Scripts\activate
```

**Step 5: Upgrade pip**

```bash
python -m pip install --upgrade pip
```

**Step 6: Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 7: Run the application**

```bash
python app.py
```

**Step 8: Open in your browser**

```text
http://127.0.0.1:5000
```

Allow webcam and microphone permissions when prompted.

### Linux / macOS Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in Chrome or Edge.

---

## 🤖 How to Train the AI Model

SignVoice AI initially uses a custom-trained gesture recognition model. It does not include a pretrained ISL dataset.

Follow these steps:

**Step 1: Start the application**

Run the Flask server and open the application.

**Step 2: Start the webcam**

- Allow camera access.
- Keep your hand fully visible.
- Use a plain background.
- Maintain good lighting.

**Step 3: Select a gesture**

Choose a starter word:

- HELLO
- YES
- NO
- THANK YOU

You can also enter your own English label and Hindi meaning.

**Step 4: Capture samples**

- Hold your selected hand gesture.
- Click **Capture 40 Samples**.
- Capture different variations of the same gesture.

**Step 5: Collect multiple classes**

Collect approximately 100–300 samples per class from multiple recording sessions for better dataset diversity.

At least two different classes are required.

**Step 6: Train the AI model**

Click **Train AI Model** to train the RandomForest classifier.

**Step 7: Test recognition**

Show your trained gestures in front of the webcam and check the predicted text.

Select Hindi or English output and click **Speak** to hear the result.

---

## 🔤 A-Z Sign Alphabet Training

SignVoice AI includes A-Z alphabet buttons for custom training.

1. Start the webcam.
2. Select a letter from A to Z.
3. Perform the corresponding static hand pose.
4. Capture 40 samples.
5. Repeat for other letters.
6. Collect at least two classes.
7. Click **Train AI Model**.

**Important:** The application learns the hand poses recorded by the user. It does not contain a verified ISL or ASL alphabet dataset or pretrained alphabet model. Use a reliable sign-language reference to validate each pose.

---

## 🎤 Two-Way Communication

### Sign-to-Text

1. Start the camera.
2. Show a trained hand gesture.
3. The model predicts the gesture.
4. The application displays the corresponding text.

### Text-to-Speech

1. Select Hindi or English.
2. Generate or enter text.
3. Click **Speak Sentence**.
4. The browser reads the sentence aloud.

### Speech-to-Text

1. Select the spoken language.
2. Click **Start Listening**.
3. Allow microphone permission.
4. Speak in Hindi or English.
5. Click **Stop Listening**.
6. The recognized text appears in the sentence box.

*Speech recognition depends on browser support, microphone permission and internet connectivity. Browser speech services may process audio.*

---

## 🔌 REST API Documentation

SignVoice AI provides REST API endpoints for dataset management and AI model operations.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Check application and model status |
| POST | `/api/samples` | Add labelled gesture samples |
| POST | `/api/train` | Train the RandomForest model |
| POST | `/api/predict` | Predict a hand gesture |
| DELETE | `/api/samples` | Delete dataset and trained model |

### Sample API Request

**POST `/api/samples`**

```json
{
  "label": "HELLO",
  "hindi_label": "नमस्ते",
  "samples": [
    [0.0, 0.1, 0.2]
  ]
}
```

**Note:** The sample feature row above is abbreviated. Each sample must contain exactly 63 finite numerical values for one hand or 126 values for two hands.

Additional API restrictions:

- Labels are limited to 30 characters.
- Each request accepts up to 500 samples.
- Prediction returns HTTP 409 if the model has not been trained.
- API errors are returned in JSON format.

Example error:

```json
{
  "error": "Error description"
}
```

---

## 🧠 Machine Learning Workflow

The application follows this workflow:

```text
Webcam Input
     |
     v
Hand Detection
     |
     v
MediaPipe Landmarks
     |
     v
Feature Extraction
     |
     v
Dataset Collection
     |
     v
RandomForest Training
     |
     v
Gesture Prediction
     |
     v
Hindi / English Text
     |
     v
Text-to-Speech
```

### Model Details

- Algorithm: RandomForest Classifier
- Input: 63 or 126 hand landmark values
- Training: User-collected gesture dataset
- Output: Predicted custom gesture label
- Storage: Generated model inside `artifacts/`

---

## ⚠️ Research Limitations

SignVoice AI is a student research prototype for custom static-pose vocabulary recognition.

Current limitations:

1. It does not provide a complete Indian Sign Language translator.
2. It requires users to collect their own gesture samples.
3. It primarily recognizes static hand poses.
4. Dynamic sign recognition is not implemented.
5. Facial expressions and full sign-language grammar are not supported.
6. Model accuracy may be optimistic because random holdout frames can be correlated.
7. Recognition performance may vary with different users, lighting and camera positions.

For meaningful research evaluation, use independent signer/session test data and report per-class precision, recall, F1-score and confusion matrices.

Qualified ISL interpreters and Deaf/Hard-of-Hearing participants should be involved in dataset validation and accessibility testing.

**Safety:** Do not use this prototype for emergency, medical, legal or other high-stakes communication.

---

## 🔮 Future Scope

The following improvements can make SignVoice AI a more advanced final-year project:

- Dynamic sign language recognition.
- LSTM / 1D CNN / Transformer-based models.
- Verified Indian Sign Language dataset integration.
- Two-hand gesture recognition.
- Facial expression recognition.
- Sentence and phrase-level translation.
- Improved signer-independent model evaluation.
- Confusion matrix and performance dashboard.
- Android application using Flutter.
- Firebase Authentication and Firestore integration.
- User profiles and personalized gesture datasets.
- Better privacy and accessibility controls.

---

## 🔐 Security & Privacy

This application is designed for local development and academic demonstration.

Before production deployment:

- Disable Flask debug mode.
- Add secure user authentication.
- Implement CSRF protection.
- Validate and limit API uploads.
- Use secure production server settings.
- Protect stored datasets and trained models.
- Obtain consent before collecting gesture or voice data.
- Provide suitable privacy and data deletion controls.

Do not expose the Flask development server publicly without appropriate security improvements.

---

## 🎓 Project Information

| Field | Details |
|---|---|
| Project Name | SignVoice AI |
| Project Type | Final Year Project |
| Domain | Artificial Intelligence & Machine Learning |
| Category | Computer Vision |
| Backend | Python Flask |
| Database | SQLite |
| AI Technology | MediaPipe + RandomForest |
| Interface | HTML, CSS, JavaScript |
| Application Type | Web Application Prototype |

---

## 👨‍💻 Developer

**Developed as a Final Year Computer Science Engineering Project.**

**Project:** SignVoice AI

**GitHub:** [dharmendra-developer](https://github.com/dharmendra-developer)

---

## ⭐ Support

If you find this project useful for learning, research or academic purposes, consider giving the repository a ⭐ on GitHub.

**SignVoice AI — Breaking Communication Barriers Through Technology. 🤟**

