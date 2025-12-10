# OCR Pipeline Assignment – Handwritten Document PII Extraction

A complete OCR pipeline for extracting text from handwritten documents and detecting Personally Identifiable Information (PII).

## Features

- **Image Preprocessing**: Automatic rotation correction, noise reduction, and contrast enhancement
- **OCR**: Supports both EasyOCR and pytesseract (with automatic fallback)
- **Text Cleaning**: Removes OCR artifacts and normalizes text
- **PII Detection**: Detects emails, phone numbers, SSN, credit cards, dates, names, addresses, and medical record numbers
- **Image Redaction**: Creates redacted versions of images with PII blacked out

## Installation

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. Install OCR Engine (Choose One)

#### Option A: EasyOCR (Recommended for handwritten text)
EasyOCR should work automatically if PyTorch installs correctly. If you encounter DLL errors on Windows, use Option B.

#### Option B: Tesseract OCR (Fallback)
If EasyOCR fails, the code will automatically use pytesseract, which requires Tesseract OCR to be installed:

**Windows:**
- Download from: https://github.com/UB-Mannheim/tesseract/wiki
- Or use Chocolatey: `choco install tesseract`
- Ensure `tesseract.exe` is in your PATH

**Linux:**
```bash
sudo apt-get install tesseract-ocr
```

**macOS:**
```bash
brew install tesseract
```

## Usage

### Basic Usage

```python
from main import OCRPipeline

# Initialize pipeline
pipeline = OCRPipeline()

# Process a document
results = pipeline.process_document(
    image_path="path/to/your/image.jpg",
    output_dir="output",
    create_redacted=True
)

# Access results
print("Extracted Text:", results['extracted_text'])
print("PII Detected:", results['pii_detected'])
```

### Command Line Usage

```bash
python main.py
```

The script will prompt you for the image path, or you can press Enter to use 'sample.jpg' as default.

### Programmatic Usage

```python
from main import OCRPipeline

# Initialize
pipeline = OCRPipeline()

# Process document
results = pipeline.process_document(
    image_path="document.jpg",
    output_dir="output",
    create_redacted=True
)

# Results are saved to:
# - output/document_results.json (JSON with all results)
# - output/document_redacted.jpg (Redacted image, if PII found)
```

## Output

The pipeline generates:

1. **JSON Results File**: Contains extracted text, OCR regions count, and all detected PII
2. **Redacted Image** (optional): Original image with detected PII blacked out

### Example Output Structure

```json
{
  "input_image": "document.jpg",
  "extracted_text": "Full extracted text...",
  "ocr_regions": 15,
  "pii_detected": {
    "emails": ["john@example.com"],
    "phone_numbers": ["555-123-4567"],
    "dates": ["01/15/1980"],
    "potential_names": ["John Doe"]
  },
  "redacted_image": "output/document_redacted.jpg"
}
```

## Testing

Run the test suite to verify installation:

```bash
python test_pipeline.py
```

## Supported PII Types

- **Emails**: Standard email format detection
- **Phone Numbers**: Various formats (XXX-XXX-XXXX, (XXX) XXX-XXXX, etc.)
- **SSN**: Social Security Numbers (XXX-XX-XXXX)
- **Credit Cards**: 16-digit card numbers
- **Dates**: Various date formats (MM/DD/YYYY, DD/MM/YYYY, etc.)
- **Names**: Title case name patterns
- **Addresses**: Street addresses with numbers
- **Medical Record Numbers**: Alphanumeric MRN codes

## Pipeline Flow

```
Input Image (JPEG)
    ↓
Pre-processing (Rotation, Denoising, Enhancement)
    ↓
OCR (Text Extraction)
    ↓
Text Cleaning (Remove Artifacts)
    ↓
PII Detection (Pattern Matching)
    ↓
Image Redaction (Optional)
    ↓
Output (JSON + Redacted Image)
```

## Requirements

- Python 3.11+
- See `requirements.txt` for Python package dependencies
- OCR engine (EasyOCR or Tesseract)

## Troubleshooting

### EasyOCR DLL Error on Windows
If you see a DLL initialization error with EasyOCR, the code will automatically fall back to pytesseract. Make sure Tesseract OCR is installed.

### Tesseract Not Found
If pytesseract can't find Tesseract:
- Ensure Tesseract is installed
- Add Tesseract to your system PATH
- Or set the path manually in code: `pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'`

### No OCR Results
- Ensure the image is clear and readable
- Try different preprocessing settings
- For handwritten text, EasyOCR generally performs better than Tesseract

## License

This project is created for the OCR Pipeline Assignment.

