"""
DriveAid AI - Intelligent Vehicle Diagnostic Assistant

A simple, user-friendly AI system that helps normal people fix their vehicle issues
using multimodal inputs (text, audio, images, video) and Google's Gemini AI.

Features:
- Multimodal input processing (text, audio, images, videos)
- Multilingual support (English, Sinhala, Tamil)
- User-friendly, conversational responses
- Professional filtering of unrelated queries
- Step-by-step repair guidance

Setup:
1. Install dependencies: pip install -r requirements.txt
2. Run: python main.py
3. Access API docs at: http://localhost:8000/docs

Author: AI Engineer
"""

import os
import logging
import time
import tempfile
from datetime import datetime
from typing import Optional, List, Dict, Any
from io import BytesIO

# Core imports
try:
    import speech_recognition as sr
except ImportError:
    sr = None
    
import numpy as np
from PIL import Image

try:
    import moviepy.editor as mp
except ImportError:
    mp = None

# FastAPI imports
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Google Gemini AI
import google.generativeai as genai

# =============================================================================
# CONFIGURATION
# =============================================================================

# API Configuration
GEMINI_API_KEY = "AIzaSyB9MaamxAiAfrn-EF5EJAk42sIUTuG5aEo"
HOST = "0.0.0.0"
PORT = 8000

# File Upload Limits
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB

# AI Settings
TEMPERATURE = 0.7
SUPPORTED_LANGUAGES = ["en", "si", "ta"]

# =============================================================================
# PYDANTIC MODELS
# =============================================================================

class DiagnosticRequest(BaseModel):
    text: str = Field(..., description="Vehicle problem description")
    language: str = Field(default="en", description="Language code (en/si/ta)")

class DiagnosticResponse(BaseModel):
    response: str
    is_vehicle_related: bool
    language: str
    processing_time_ms: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)

# =============================================================================
# DRIVEAID AI AGENT
# =============================================================================

class DriveAidAgent:
    """Intelligent AI agent for vehicle diagnostics using Google Gemini."""
    
    def __init__(self):
        if not GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is required")
        
        genai.configure(api_key=GEMINI_API_KEY)
        self.model = genai.GenerativeModel('gemini-1.5-flash')
        
        # Pre-defined responses for each language
        self.responses = {
            'vehicle_check_prompt': {
                'en': """Is this query about vehicles or automotive-related topics?

VEHICLE-RELATED includes:
- Cars, trucks, motorcycles, vehicles, automobiles
- Engine, motor, transmission, brakes, tires, wheels  
- Dashboard, warning lights, indicators, gauges, icons
- Steering, suspension, clutch, gears
- Battery, alternator, starter, electrical
- Fuel, oil, coolant, fluids
- Any car parts or automotive systems
- Vehicle sounds, noises, problems
- Driving issues, starting problems
- Dashboard warning icons or lights

RESPOND WITH ONLY "YES" OR "NO":

Query: """,
                
                'si': """මෙම ප්‍රශ්නය වාහන හෝ මෝටර් රථ සම්බන්ධ විෂයන් ගැන ද?

වාහන සම්බන්ධ ඇතුළත් වන්නේ:
- කාර්, ට්‍රක්, මෝටර් සයිකල්, වාහන
- එන්ජිම, මෝටරය, ට්‍රාන්ස්මිෂන්, බ්‍රේක්, ටයර්
- ඩෑෂ්බෝඩ්, අනතුරු ඇඟවීමේ ප්‍රදීප, දර්ශක, අයිකන
- ස්ටියරිං, සස්පෙන්ෂන්, ක්ලච්, ගියර්
- බැටරිය, ඇල්ටර්නේටර්, ස්ටාර්ටර්
- ඉන්ධන, තෙල්, කූලන්ට්
- ඕනෑම කාර් කොටසක් හෝ වාහන පද්ධතියක්
- වාහන ශබ්ද, ගැටලු
- ඩෑෂ්බෝඩ් අනතුරු ඇඟවීමේ අයිකන

"ඔව්" හෝ "නැත" පමණක් ලබා දෙන්න:

ප්‍රශ්නය: """,
                
                'ta': """இந்த கேள்வி வாகனங்கள் அல்லது வாகன தொடர்பான தலைப்புகள் பற்றியதா?

வாகன தொடர்பான உள்ளடக்கம்:
- கார்கள், டிரக்குகள், மோட்டார் சைக்கிள்கள், வாகனங்கள்
- எஞ்சின், மோட்டார், டிரான்ஸ்மிஷன், பிரேக்குகள், டயர்கள்
- டாஷ்போர்டு, எச்சரிக்கை விளக்குகள், குறிகாட்டிகள், ஐகான்கள்
- ஸ்டீயரிங், சஸ்பென்ஷன், கிளட்ச், கியர்கள்
- பேட்டரி, ஆல்டர்னேட்டர், ஸ்டார்ட்டர்
- எரிபொருள், எண்ணெய், கூலன்ட்
- எந்த கார் பாகங்கள் அல்லது வாகன அமைப்புகள்
- வாகன ஒலிகள், பிரச்சினைகள்
- டாஷ்போர்டு எச்சரிக்கை ஐகான்கள்

"ஆம்" அல்லது "இல்லை" மட்டும் பதிலளியுங்கள்:

கேள்வி: """
            },
            'diagnostic_prompt': {
                'unified': """You are DriveAid AI, a friendly vehicle diagnostic assistant. Provide concise, practical vehicle repair guidance in 80-120 words.

CRITICAL INSTRUCTIONS:
- Keep response between 80-120 words maximum
- Include: Problem identification, 2-3 simple repair steps, safety warning if needed, professional help recommendation if complex
- Be friendly, clear, and practical
- Focus on immediate actionable solutions

IMPORTANT: Provide your response in THREE languages in this exact format:

ENGLISH:
[Your complete vehicle diagnostic response in English here]

SINHALA:
[Complete translation of the same response in Sinhala here]

TAMIL:
[Complete translation of the same response in Tamil here]

Make sure each language section is complete and properly translated. Analyze this vehicle problem and provide optimal guidance:"""
            },
            'out_of_scope': {
                'en': "Out of scope, please retry",
                'si': "විෂය පථයෙන් බැහැරයි, නැවත උත්සාහ කරන්න",
                'ta': "விஷயத்திற்கு வெளியே, தயவுசெய்து மீண்டும் முயற்சிக்கவும்"
            }
        }
    
    async def check_vehicle_relevance(self, text: str, language: str) -> bool:
        """Ask Gemini AI to determine if the query is vehicle-related."""
        try:
            prompt = self.responses['vehicle_check_prompt'][language]
            content = [f"{prompt}{text}"]
            
            response = self.model.generate_content(
                content,
                generation_config=genai.types.GenerationConfig(
                    max_output_tokens=10,  # Very short response
                    temperature=0.1,  # Low temperature for consistent binary response
                )
            )
            
            if response and response.text:
                response_text = response.text.strip().upper()
                # Check for positive responses in different languages
                positive_responses = ["YES", "ඔව්", "ඔව", "ஆம்", "ஆம", "OUI", "JA", "SÍ"]
                negative_responses = ["NO", "නැත", "නැහැ", "இல்லை", "அல்ல", "NON", "NEIN", "TIDAK"]
                
                # Check for positive indicators
                is_positive = any(pos in response_text for pos in positive_responses)
                is_negative = any(neg in response_text for neg in negative_responses)
                
                # If it contains vehicle-related keywords, assume positive
                vehicle_keywords = ["VEHICLE", "CAR", "AUTO", "ENGINE", "වාහන", "කාර්", "என்ஜின்", "வாகன"]
                has_vehicle_keywords = any(keyword in response_text for keyword in vehicle_keywords)
                
                is_vehicle_related = is_positive or (not is_negative and has_vehicle_keywords)
                
                logger.info(f"Vehicle relevance check - Response: '{response_text}', Is vehicle: {is_vehicle_related}")
                return is_vehicle_related
            else:
                logger.warning("Empty response from vehicle relevance check")
                return False
                
        except Exception as e:
            logger.error(f"Vehicle relevance check error: {e}")
            # Default to vehicle-related if check fails to avoid blocking valid queries
            return True
    
    async def analyze_with_gemini(self, content_list: List, language: str) -> str:
        """Analyze content using Gemini AI with unified multilingual response."""
        try:
            # Use unified prompt that generates all three languages
            prompt = self.responses['diagnostic_prompt']['unified']
            content_list.insert(0, prompt)
            
            # Use higher token limit to accommodate all three languages
            max_tokens = 2000  # Higher limit for trilingual response
            
            logger.info(f"Sending to Gemini: {len(content_list)} content items, Requesting trilingual response, Max tokens: {max_tokens}")
            
            response = self.model.generate_content(
                content_list,
                generation_config=genai.types.GenerationConfig(
                    max_output_tokens=max_tokens,
                    temperature=TEMPERATURE,
                    stop_sequences=None,
                )
            )
            
            if response and response.text:
                full_response = response.text.strip()
                logger.info(f"Gemini trilingual response received: {len(full_response)} characters")
                
                # Extract the appropriate language section
                extracted_response = self.extract_language_response(full_response, language)
                
                if extracted_response:
                    logger.info(f"Extracted {language} response: {len(extracted_response)} characters")
                    return extracted_response
                else:
                    # Fallback: if extraction fails, try to use the full response
                    logger.warning(f"Failed to extract {language} section, using fallback")
                    return self.fallback_language_response(full_response, language)
            else:
                logger.warning("Empty response from Gemini")
                return "I couldn't analyze your vehicle problem. Please try again."
            
        except Exception as e:
            logger.error(f"Gemini AI error: {e}")
            return f"Service temporarily unavailable. Please try again."
    
    def extract_language_response(self, full_response: str, target_language: str) -> str:
        """Extract the specific language section from trilingual response."""
        try:
            # Define section markers
            markers = {
                'en': ('ENGLISH:', 'SINHALA:'),
                'si': ('SINHALA:', 'TAMIL:'),
                'ta': ('TAMIL:', None)  # Tamil is last, no end marker
            }
            
            start_marker, end_marker = markers.get(target_language, ('ENGLISH:', 'SINHALA:'))
            
            # Find start position
            start_pos = full_response.find(start_marker)
            if start_pos == -1:
                return None
            
            start_pos += len(start_marker)
            
            # Find end position
            if end_marker:
                end_pos = full_response.find(end_marker)
                if end_pos == -1:
                    end_pos = len(full_response)
            else:
                end_pos = len(full_response)
            
            # Extract and clean the section
            extracted = full_response[start_pos:end_pos].strip()
            
            # Remove any remaining section markers that might be included
            for marker in ['ENGLISH:', 'SINHALA:', 'TAMIL:']:
                extracted = extracted.replace(marker, '').strip()
            
            return extracted if len(extracted) > 20 else None
            
        except Exception as e:
            logger.error(f"Error extracting {target_language} response: {e}")
            return None
    
    def fallback_language_response(self, full_response: str, target_language: str) -> str:
        """Fallback method if language extraction fails."""
        try:
            # Simple fallback: return first meaningful paragraph
            paragraphs = full_response.split('\n\n')
            if paragraphs:
                first_paragraph = paragraphs[0].strip()
                return first_paragraph if len(first_paragraph) > 20 else full_response[:200] + "..."
            
            return full_response[:200] + "..." if len(full_response) > 200 else full_response
            
        except Exception as e:
            logger.error(f"Fallback extraction error: {e}")
            return "Service temporarily unavailable. Please try again."
    
    async def diagnose(
        self, 
        text: str = "", 
        language: str = "en",
        image: Optional[bytes] = None,
        audio_transcript: Optional[str] = None,
        video_frames: Optional[List[bytes]] = None
    ) -> Dict[str, Any]:
        """Main diagnosis method with LLM-based relevance checking."""
        
        logger.info(f"Starting diagnosis - Text: '{text[:50]}...', Language: {language}")
        
        # Combine all text inputs
        full_text = f"{text} {audio_transcript or ''}".strip()
        
        # If no text and no multimedia, return error
        if not full_text and not image and not video_frames:
            return {
                "response": self.responses['out_of_scope'][language],
                "is_vehicle_related": False,
                "language": language
            }
        
        # Use a default description if no text provided but multimedia exists
        if not full_text and (image or video_frames):
            full_text = "Please analyze this media for vehicle issues"
        
        # Check vehicle relevance using Gemini AI
        is_vehicle = await self.check_vehicle_relevance(full_text, language)
        
        if not is_vehicle:
            logger.info("Non-vehicle query detected by AI, returning out-of-scope response")
            return {
                "response": self.responses['out_of_scope'][language],
                "is_vehicle_related": False,
                "language": language
            }
        
        # Prepare content for Gemini analysis
        content = [f"Vehicle Problem: {full_text}"]
        
        # Add image if provided
        if image:
            try:
                img = Image.open(BytesIO(image))
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                content.append(img)
                content.append("Please analyze this image for vehicle issues.")
                logger.info("Image added to analysis")
            except Exception as e:
                logger.warning(f"Image processing error: {e}")
        
        # Add video frames if provided
        if video_frames:
            for i, frame_bytes in enumerate(video_frames[:3]):  # Limit to 3 frames
                try:
                    img = Image.open(BytesIO(frame_bytes))
                    if img.mode != 'RGB':
                        img = img.convert('RGB')
                    content.append(img)
                    content.append(f"Video frame {i+1}: Analyze for vehicle issues.")
                    logger.info(f"Video frame {i+1} added to analysis")
                except Exception as e:
                    logger.warning(f"Video frame processing error: {e}")
        
        # Get AI analysis
        logger.info("Sending to Gemini for analysis...")
        ai_response = await self.analyze_with_gemini(content, language)
        
        logger.info(f"Analysis complete - Response length: {len(ai_response)}")
        
        return {
            "response": ai_response,
            "is_vehicle_related": True,
            "language": language
        }

# =============================================================================
# MULTIMODAL PROCESSING
# =============================================================================

class AudioProcessor:
    """Audio processing for speech-to-text conversion."""
    
    def __init__(self):
        if sr:
            self.recognizer = sr.Recognizer()
        else:
            self.recognizer = None
    
    async def transcribe_audio(self, audio_content: bytes, language: str = "en") -> str:
        """Convert audio to text using speech recognition."""
        if not sr or not self.recognizer:
            return "Speech recognition not available"
            
        try:
            # Save audio to temporary file
            temp_file = os.path.join(tempfile.gettempdir(), f"audio_{int(time.time())}.wav")
            with open(temp_file, "wb") as f:
                f.write(audio_content)
            
            # Load and transcribe
            with sr.AudioFile(temp_file) as source:
                audio = self.recognizer.record(source)
            
            # Language mapping for speech recognition
            lang_map = {"en": "en-US", "si": "si-LK", "ta": "ta-IN"}
            lang_code = lang_map.get(language, "en-US")
            
            text = self.recognizer.recognize_google(audio, language=lang_code)
            
            # Clean up
            if os.path.exists(temp_file):
                os.unlink(temp_file)
            return text
            
        except Exception as e:
            return "Audio processing failed"

class VideoProcessor:
    """Video processing for frame extraction."""
    
    async def extract_frames(self, video_content: bytes, max_frames: int = 3) -> List[bytes]:
        """Extract key frames from video."""
        if not mp:
            return []
            
        try:
            # Save video to temporary file
            temp_file = os.path.join(tempfile.gettempdir(), f"video_{int(time.time())}.mp4")
            with open(temp_file, "wb") as f:
                f.write(video_content)
            
            # Load video and extract frames
            clip = mp.VideoFileClip(temp_file)
            duration = clip.duration
            
            # Extract frames at regular intervals
            frame_times = np.linspace(0, duration, min(max_frames, int(duration) + 1))
            frames = []
            
            for t in frame_times:
                frame = clip.get_frame(t)
                img = Image.fromarray(frame.astype('uint8'))
                
                # Convert to bytes
                img_bytes = BytesIO()
                img.save(img_bytes, format='JPEG', quality=85)
                frames.append(img_bytes.getvalue())
            
            clip.close()
            if os.path.exists(temp_file):
                os.unlink(temp_file)
            return frames
            
        except Exception as e:
            return []

# =============================================================================
# FASTAPI APPLICATION
# =============================================================================

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize services
try:
    ai_agent = DriveAidAgent()
    logger.info("✅ DriveAid AI Agent initialized")
except Exception as e:
    logger.error(f"❌ Failed to initialize AI Agent: {e}")
    raise

try:
    audio_processor = AudioProcessor()
    logger.info("✅ Audio Processor initialized")
except Exception as e:
    logger.warning(f"⚠️  Audio Processor initialization warning: {e}")
    audio_processor = None

try:
    video_processor = VideoProcessor()
    logger.info("✅ Video Processor initialized")
except Exception as e:
    logger.warning(f"⚠️  Video Processor initialization warning: {e}")
    video_processor = None

# Create FastAPI app
app = FastAPI(
    title="DriveAid AI",
    description="Intelligent Vehicle Diagnostic Assistant with Multimodal AI Support - Specialized endpoints available for text, image, audio, and video inputs",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================================================================
# API ENDPOINTS
# =============================================================================

@app.get("/")
async def root():
    """Root endpoint with system information."""
    return {
        "name": "DriveAid AI",
        "description": "Intelligent Vehicle Diagnostic Assistant",
        "version": "1.0.0",
        "status": "operational",
        "features": {
            "multimodal_analysis": True,
            "multilingual_support": True,
            "supported_languages": SUPPORTED_LANGUAGES,
            "ai_powered": True,
            "optional_text": True
        },
        "endpoints": {
            "health": "/health",
            "multimodal_diagnosis": "/diagnose-multimodal",
            "text_diagnosis": "/diagnose-text",
            "image_diagnosis": "/diagnose-image",
            "audio_diagnosis": "/diagnose-audio",
            "video_diagnosis": "/diagnose-video",
            "test": "/test",
            "documentation": "/docs"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "services": {
            "gemini_ai": "available" if GEMINI_API_KEY else "not_configured",
            "speech_recognition": "available" if sr else "not_available",
            "image_processing": "available",
            "video_processing": "available" if mp else "not_available"
        }
    }

@app.get("/test")
async def test_gemini():
    """Test Gemini AI connection."""
    try:
        test_result = await ai_agent.diagnose("My car engine makes noise", "en")
        return {"status": "success", "test_result": test_result}
    except Exception as e:
        return {"status": "error", "error": str(e)}

@app.post("/diagnose-multimodal", response_model=DiagnosticResponse)
async def diagnose_multimodal(
    language: str = Form(default="en", description="Language code (en/si/ta)"),
    text: Optional[str] = Form(None, description="Vehicle problem description - can be used alone or with multimedia"),
    image: Optional[UploadFile] = File(None, description="Image of vehicle issue (JPG, PNG, WebP)"),
    audio: Optional[UploadFile] = File(None, description="Audio recording (WAV, MP3, M4A)"),
    video: Optional[UploadFile] = File(None, description="Video of vehicle issue (MP4, AVI, MOV)")
):
    """
    Unified vehicle diagnosis endpoint supporting both text-only and multimodal inputs.
    
    Use this endpoint for all diagnostic needs:
    - Text-only requests: Just provide the 'text' and 'language' parameters
    - Multimodal requests: Provide any combination of text, image, audio, or video
    
    At least one input type (text, image, audio, or video) is required.
    """
    start_time = time.time()
    
    try:
        # Validate language
        if language not in SUPPORTED_LANGUAGES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported language. Use: {SUPPORTED_LANGUAGES}"
            )
        
        # Validate that at least some input is provided
        if not text and not image and not audio and not video:
            raise HTTPException(
                status_code=400,
                detail="Please provide at least one input: text (for text-only diagnosis), image, audio, or video"
            )
        
        # Validate file types
        if image and image.filename:
            if not any(image.filename.lower().endswith(ext) for ext in ['.jpg', '.jpeg', '.png', '.webp', '.bmp']):
                raise HTTPException(status_code=400, detail="Image must be JPG, PNG, WebP, or BMP")
        
        if audio and audio.filename:
            if not any(audio.filename.lower().endswith(ext) for ext in ['.wav', '.mp3', '.m4a', '.flac', '.ogg']):
                raise HTTPException(status_code=400, detail="Audio must be WAV, MP3, M4A, FLAC, or OGG")
        
        if video and video.filename:
            if not any(video.filename.lower().endswith(ext) for ext in ['.mp4', '.avi', '.mov', '.mkv', '.webm']):
                raise HTTPException(status_code=400, detail="Video must be MP4, AVI, MOV, MKV, or WebM")
        
        # Process audio if provided
        audio_transcript = None
        if audio and audio_processor:
            try:
                content = await audio.read()
                if len(content) > MAX_FILE_SIZE:
                    raise HTTPException(status_code=413, detail="Audio file too large")
                audio_transcript = await audio_processor.transcribe_audio(content, language)
                logger.info(f"Audio transcribed: {audio_transcript[:100] if audio_transcript else 'None'}")
            except Exception as e:
                logger.warning(f"Audio processing failed: {e}")
                audio_transcript = "Audio processing failed"
        
        # Process image if provided
        image_content = None
        if image:
            try:
                content = await image.read()
                if len(content) > MAX_FILE_SIZE:
                    raise HTTPException(status_code=413, detail="Image file too large")
                image_content = content
                logger.info("Image processed successfully")
            except Exception as e:
                logger.warning(f"Image processing failed: {e}")
        
        # Process video if provided
        video_frames = None
        if video and video_processor:
            try:
                content = await video.read()
                if len(content) > MAX_FILE_SIZE:
                    raise HTTPException(status_code=413, detail="Video file too large")
                video_frames = await video_processor.extract_frames(content)
                logger.info(f"Video processed: {len(video_frames) if video_frames else 0} frames extracted")
            except Exception as e:
                logger.warning(f"Video processing failed: {e}")
                video_frames = []
        
        # Get comprehensive diagnosis
        result = await ai_agent.diagnose(
            text=text or "",
            language=language,
            image=image_content,
            audio_transcript=audio_transcript,
            video_frames=video_frames
        )
        
        processing_time = (time.time() - start_time) * 1000
        
        return DiagnosticResponse(
            response=result["response"],
            is_vehicle_related=result["is_vehicle_related"],
            language=result["language"],
            processing_time_ms=processing_time
        )
        
    except Exception as e:
        logger.error(f"Multimodal diagnosis error: {e}")
        raise HTTPException(status_code=500, detail=f"Diagnosis failed: {str(e)}")

@app.post("/diagnose-text", response_model=DiagnosticResponse)
async def diagnose_text(
    language: str = Form(default="en", description="Language code (en/si/ta)"),
    text: str = Form(..., description="Vehicle problem description")
):
    """
    Text-only vehicle diagnosis endpoint.
    
    Send a vehicle problem description as text and get AI-powered diagnostic guidance.
    """
    start_time = time.time()
    
    try:
        # Validate language
        if language not in SUPPORTED_LANGUAGES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported language. Use: {SUPPORTED_LANGUAGES}"
            )
        
        # Get text-only diagnosis
        result = await ai_agent.diagnose(
            text=text,
            language=language
        )
        
        processing_time = (time.time() - start_time) * 1000
        
        return DiagnosticResponse(
            response=result["response"],
            is_vehicle_related=result["is_vehicle_related"],
            language=result["language"],
            processing_time_ms=processing_time
        )
        
    except Exception as e:
        logger.error(f"Text diagnosis error: {e}")
        raise HTTPException(status_code=500, detail=f"Diagnosis failed: {str(e)}")

@app.post("/diagnose-image", response_model=DiagnosticResponse)
async def diagnose_image(
    language: str = Form(default="en", description="Language code (en/si/ta)"),
    image: UploadFile = File(..., description="Image of vehicle issue (JPG, PNG, WebP)"),
    text: Optional[str] = Form(None, description="Optional description to accompany the image")
):
    """
    Image-based vehicle diagnosis endpoint.
    
    Upload an image of your vehicle issue and get AI-powered diagnostic guidance.
    You can optionally include a text description.
    """
    start_time = time.time()
    
    try:
        # Validate language
        if language not in SUPPORTED_LANGUAGES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported language. Use: {SUPPORTED_LANGUAGES}"
            )
        
        # Validate file type
        if not any(image.filename.lower().endswith(ext) for ext in ['.jpg', '.jpeg', '.png', '.webp', '.bmp']):
            raise HTTPException(status_code=400, detail="Image must be JPG, PNG, WebP, or BMP")
        
        # Process image
        image_content = None
        try:
            content = await image.read()
            if len(content) > MAX_FILE_SIZE:
                raise HTTPException(status_code=413, detail="Image file too large")
            image_content = content
            logger.info("Image processed successfully")
        except Exception as e:
            logger.warning(f"Image processing failed: {e}")
            raise HTTPException(status_code=500, detail=f"Image processing failed: {str(e)}")
        
        # Get diagnosis
        result = await ai_agent.diagnose(
            text=text or "Please analyze this vehicle image",
            language=language,
            image=image_content
        )
        
        processing_time = (time.time() - start_time) * 1000
        
        return DiagnosticResponse(
            response=result["response"],
            is_vehicle_related=result["is_vehicle_related"],
            language=result["language"],
            processing_time_ms=processing_time
        )
        
    except Exception as e:
        logger.error(f"Image diagnosis error: {e}")
        raise HTTPException(status_code=500, detail=f"Diagnosis failed: {str(e)}")

@app.post("/diagnose-audio", response_model=DiagnosticResponse)
async def diagnose_audio(
    language: str = Form(default="en", description="Language code (en/si/ta)"),
    audio: UploadFile = File(..., description="Audio recording (WAV, MP3, M4A)"),
    text: Optional[str] = Form(None, description="Optional text description to supplement the audio")
):
    """
    Audio-based vehicle diagnosis endpoint.
    
    Upload an audio recording of your vehicle issue (like an unusual noise)
    and get AI-powered diagnostic guidance. Speech will be transcribed automatically.
    """
    start_time = time.time()
    
    try:
        # Validate language
        if language not in SUPPORTED_LANGUAGES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported language. Use: {SUPPORTED_LANGUAGES}"
            )
        
        # Check audio processor availability
        if not audio_processor:
            raise HTTPException(
                status_code=503,
                detail="Audio processing service is not available"
            )
        
        # Validate file type
        if not any(audio.filename.lower().endswith(ext) for ext in ['.wav', '.mp3', '.m4a', '.flac', '.ogg']):
            raise HTTPException(status_code=400, detail="Audio must be WAV, MP3, M4A, FLAC, or OGG")
        
        # Process audio
        audio_transcript = None
        try:
            content = await audio.read()
            if len(content) > MAX_FILE_SIZE:
                raise HTTPException(status_code=413, detail="Audio file too large")
            audio_transcript = await audio_processor.transcribe_audio(content, language)
            logger.info(f"Audio transcribed: {audio_transcript[:100] if audio_transcript else 'None'}")
        except Exception as e:
            logger.warning(f"Audio processing failed: {e}")
            audio_transcript = "Audio processing failed"
        
        # Combine user text and transcription
        full_text = f"{text + ': ' if text else ''}Audio transcription: {audio_transcript}"
        
        # Get diagnosis
        result = await ai_agent.diagnose(
            text=full_text,
            language=language
        )
        
        processing_time = (time.time() - start_time) * 1000
        
        return DiagnosticResponse(
            response=result["response"],
            is_vehicle_related=result["is_vehicle_related"],
            language=result["language"],
            processing_time_ms=processing_time
        )
        
    except Exception as e:
        logger.error(f"Audio diagnosis error: {e}")
        raise HTTPException(status_code=500, detail=f"Diagnosis failed: {str(e)}")

@app.post("/diagnose-video", response_model=DiagnosticResponse)
async def diagnose_video(
    language: str = Form(default="en", description="Language code (en/si/ta)"),
    video: UploadFile = File(..., description="Video of vehicle issue (MP4, AVI, MOV)"),
    text: Optional[str] = Form(None, description="Optional description to accompany the video")
):
    """
    Video-based vehicle diagnosis endpoint.
    
    Upload a video of your vehicle issue and get AI-powered diagnostic guidance.
    Key frames will be extracted and analyzed automatically.
    """
    start_time = time.time()
    
    try:
        # Validate language
        if language not in SUPPORTED_LANGUAGES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported language. Use: {SUPPORTED_LANGUAGES}"
            )
        
        # Check video processor availability
        if not video_processor:
            raise HTTPException(
                status_code=503,
                detail="Video processing service is not available"
            )
        
        # Validate file type
        if not any(video.filename.lower().endswith(ext) for ext in ['.mp4', '.avi', '.mov', '.mkv', '.webm']):
            raise HTTPException(status_code=400, detail="Video must be MP4, AVI, MOV, MKV, or WebM")
        
        # Process video
        video_frames = None
        try:
            content = await video.read()
            if len(content) > MAX_FILE_SIZE:
                raise HTTPException(status_code=413, detail="Video file too large")
            video_frames = await video_processor.extract_frames(content)
            logger.info(f"Video processed: {len(video_frames) if video_frames else 0} frames extracted")
        except Exception as e:
            logger.warning(f"Video processing failed: {e}")
            raise HTTPException(status_code=500, detail=f"Video processing failed: {str(e)}")
        
        if not video_frames:
            raise HTTPException(status_code=500, detail="Failed to extract frames from video")
        
        # Get diagnosis
        result = await ai_agent.diagnose(
            text=text or "Please analyze this vehicle video",
            language=language,
            video_frames=video_frames
        )
        
        processing_time = (time.time() - start_time) * 1000
        
        return DiagnosticResponse(
            response=result["response"],
            is_vehicle_related=result["is_vehicle_related"],
            language=result["language"],
            processing_time_ms=processing_time
        )
        
    except Exception as e:
        logger.error(f"Video diagnosis error: {e}")
        raise HTTPException(status_code=500, detail=f"Diagnosis failed: {str(e)}")
# =============================================================================
# MAIN APPLICATION
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    
    print("🚗 Starting DriveAid AI - Vehicle Diagnostic Assistant")
    print(f"📡 Server: http://{HOST}:{PORT}")
    print(f"📚 API Docs: http://{HOST}:{PORT}/docs")
    print("✅ Ready to help fix vehicle issues!")
    
    uvicorn.run(
        "main:app",
        host=HOST,
        port=PORT,
        reload=False,
        log_level="info"
    )
