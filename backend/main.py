from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from transformers import pipeline
import PyPDF2
import io

app = FastAPI(title="AI Summarization API")

# Allow frontend to communicate with backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the HuggingFace summarization model [cite: 83]
# Using a lightweight model for faster local execution
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")

def extract_text_from_pdf(file_bytes):
    """Extract text from uploaded files [cite: 52]"""
    try:
        reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
        text = ""
        for page in reader.pages:
            text += page.extract_text() + " "
        return text.strip()
    except Exception as e:
        raise HTTPException(status_code=400, detail="Error reading PDF file.")

@app.post("/api/summarize")
async def summarize_content(
    text: str = Form(None), 
    file: UploadFile = File(None)
):
    content_to_summarize = ""

    # 1. Input Handling [cite: 48]
    if file and file.filename.endswith('.pdf'):
        file_bytes = await file.read()
        content_to_summarize = extract_text_from_pdf(file_bytes)
    elif text:
        content_to_summarize = text
    else:
        raise HTTPException(status_code=400, detail="Please provide text or a PDF file.")

    # 2. Clean and preprocess text [cite: 53]
    if len(content_to_summarize.split()) < 30:
        raise HTTPException(status_code=400, detail="Text is too short to summarize.")

    # 3. Summarization [cite: 54]
    try:
        # Generate summary using AI [cite: 55]
        summary = summarizer(content_to_summarize, max_length=130, min_length=30, do_sample=False)
        
        # Returns summarized output [cite: 77]
        return {
            "original_length": len(content_to_summarize.split()),
            "summary": summary[0]['summary_text']
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)