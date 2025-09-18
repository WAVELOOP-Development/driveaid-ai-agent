# DriveAid AI

![DriveAid AI Logo](https://img.shields.io/badge/DriveAid-AI-blue)
![Version](https://img.shields.io/badge/version-1.0.0-green)
![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100.0%2B-teal)

## Intelligent Vehicle Diagnostic Assistant

DriveAid AI is a user-friendly AI system designed to help people diagnose and fix vehicle issues using Google's Gemini AI. The system accepts multimodal inputs (text, audio, images, videos) and provides concise, actionable repair guidance in multiple languages.

### Features

- **Multimodal Input Processing**: Analyze vehicle issues through text, audio, images, and videos
- **Multilingual Support**: Get diagnostics in English, Sinhala, and Tamil
- **User-friendly Responses**: Concise, practical vehicle repair guidance (80-120 words)
- **Content Filtering**: Automatic filtering of non-vehicle related queries
- **Step-by-Step Guidance**: Actionable repair steps with safety warnings

## Table of Contents

- [Installation](#installation)
- [Configuration](#configuration)
- [Running the Server](#running-the-server)
- [API Documentation](#api-documentation)
- [API Endpoints](#api-endpoints)
- [Sample Usage](#sample-usage)
- [Troubleshooting](#troubleshooting)

## Installation

### Prerequisites

- Python 3.8 or higher
- Pip package manager
- Google Gemini API key

### Step 1: Clone the Repository

```bash
git clone https://your-repository-url/driveaid-ai-agent.git
cd driveaid-ai-agent
```

### Step 2: Create a Virtual Environment

```bash
# On Windows
python -m venv venv
.\venv\Scripts\activate

# On macOS/Linux
python -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

## Configuration

### Step 4: Set Up Google Gemini API Key

1. Obtain a Google Gemini API key from [Google AI Studio](https://makersuite.google.com/)
2. You can either:
   - Edit `main.py` and replace the `GEMINI_API_KEY` value with your key
   - Or set it as an environment variable:

```bash
# On Windows
set GEMINI_API_KEY=your_api_key_here

# On macOS/Linux
export GEMINI_API_KEY=your_api_key_here
```

### Optional: Configure Server Settings

You can modify these settings in `main.py`:

- `HOST`: Default is "0.0.0.0" (accessible from any network interface)
- `PORT`: Default is 8000
- `MAX_FILE_SIZE`: Maximum file upload size (default: 50MB)
- `TEMPERATURE`: AI response creativity setting (default: 0.7)

## Running the Server

### Step 5: Start the Server

```bash
python main.py
```

If successful, you should see:

```
🚗 Starting DriveAid AI - Vehicle Diagnostic Assistant
📡 Server: http://0.0.0.0:8000
📚 API Docs: http://0.0.0.0:8000/docs
✅ Ready to help fix vehicle issues!
```

### Step 6: Access the Application

- API Documentation: http://localhost:8000/docs
- API Health Check: http://localhost:8000/health
- Root Endpoint: http://localhost:8000/

## API Documentation

Interactive API documentation is available at `http://localhost:8000/docs` where you can:

- See all available endpoints
- Test API calls directly from the browser
- View request/response schemas
- Authorize API access (if applicable)

## API Endpoints

### Core Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/diagnose-multimodal` | POST | Process any combination of text, image, audio, and video inputs |
| `/diagnose-text` | POST | Text-only vehicle diagnosis |
| `/diagnose-image` | POST | Image-based vehicle diagnosis (with optional text) |
| `/diagnose-audio` | POST | Audio-based vehicle diagnosis (with optional text) |
| `/diagnose-video` | POST | Video-based vehicle diagnosis (with optional text) |

### Utility Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Root endpoint with system information |
| `/health` | GET | System health check |
| `/test` | GET | Test Gemini AI connection |

## Sample Usage

### Example 1: Text-Only Diagnosis

Using cURL:

```bash
curl -X POST "http://localhost:8000/diagnose-text" \
  -H "accept: application/json" \
  -F "language=en" \
  -F "text=My car makes a grinding noise when braking"
```

### Example 2: Image-Based Diagnosis

```bash
curl -X POST "http://localhost:8000/diagnose-image" \
  -H "accept: application/json" \
  -F "language=en" \
  -F "text=What's wrong with my dashboard?" \
  -F "image=@/path/to/dashboard_image.jpg"
```

### Example 3: Audio-Based Diagnosis

```bash
curl -X POST "http://localhost:8000/diagnose-audio" \
  -H "accept: application/json" \
  -F "language=en" \
  -F "text=Strange engine noise" \
  -F "audio=@/path/to/engine_sound.wav"
```

### Example 4: Video-Based Diagnosis

```bash
curl -X POST "http://localhost:8000/diagnose-video" \
  -H "accept: application/json" \
  -F "language=en" \
  -F "text=Car shaking when accelerating" \
  -F "video=@/path/to/car_shaking.mp4"
```

### Example 5: Multimodal Diagnosis

```bash
curl -X POST "http://localhost:8000/diagnose-multimodal" \
  -H "accept: application/json" \
  -F "language=en" \
  -F "text=My car makes this sound and the check engine light is on" \
  -F "image=@/path/to/dashboard.jpg" \
  -F "audio=@/path/to/engine_sound.wav"
```

## Language Support

DriveAid AI supports three languages:

- English (`en`)
- Sinhala (`si`)
- Tamil (`ta`)

Specify your preferred language using the `language` parameter in API requests.

## Troubleshooting

### Common Issues

1. **Missing Dependencies**: If you encounter import errors, ensure all dependencies are installed:
   ```bash
   pip install -r requirements.txt
   ```

2. **Audio Processing Not Available**: If audio transcription doesn't work, install the speech recognition package:
   ```bash
   pip install SpeechRecognition
   ```

3. **Video Processing Not Available**: For video frame extraction, install moviepy:
   ```bash
   pip install moviepy
   ```

4. **File Size Limit**: The default maximum file size is 50MB. For larger files, adjust the `MAX_FILE_SIZE` constant in `main.py`.

5. **API Key Invalid**: If you get authentication errors, verify your Gemini API key is correct and properly configured.

### Logs

Check the application logs in the console for detailed error information.

## License

[MIT License](LICENSE)

## Acknowledgements

- Google Gemini AI for powerful multimodal language processing
- FastAPI for the high-performance web framework
- SpeechRecognition for audio transcription
- MoviePy for video processing

---

DriveAid AI © 2025 | Intelligent Vehicle Diagnostic Assistant
