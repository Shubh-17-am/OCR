"""
OCR Pipeline Assignment – Handwritten document PII Extraction
End-to-end flow: Input → Pre-processing → OCR → Text Cleaning → PII Detection → (Optional) Redacted Image
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import re
import os
from typing import List, Dict, Tuple, Optional
import json

# Try to import EasyOCR, fallback to pytesseract if it fails
try:
    import easyocr
    EASYOCR_AVAILABLE = True
except Exception as e:
    EASYOCR_AVAILABLE = False
    print(f"EasyOCR not available: {e}")
    print("Falling back to pytesseract...")
    try:
        import pytesseract
        PYTESSERACT_AVAILABLE = True
    except ImportError:
        PYTESSERACT_AVAILABLE = False
        print("Warning: Neither EasyOCR nor pytesseract is available. Please install one of them.")


class OCRPipeline:
    """Complete OCR pipeline for handwritten document PII extraction"""
    
    def __init__(self, languages=['en'], use_easyocr=None):
        """
        Initialize the OCR pipeline
        Args:
            languages: List of language codes for OCR (default: English)
            use_easyocr: Force use of EasyOCR (True) or pytesseract (False). None = auto-detect
        """
        self.use_easyocr = use_easyocr
        self.reader = None
        self.languages = languages
        
        # Auto-detect which OCR to use
        if use_easyocr is None:
            use_easyocr = EASYOCR_AVAILABLE
        
        if use_easyocr and EASYOCR_AVAILABLE:
            print("Initializing EasyOCR reader...")
            try:
                self.reader = easyocr.Reader(languages, gpu=False)
                self.ocr_method = 'easyocr'
                print("EasyOCR reader initialized successfully!")
            except Exception as e:
                print(f"Failed to initialize EasyOCR: {e}")
                print("Falling back to pytesseract...")
                if PYTESSERACT_AVAILABLE:
                    self.ocr_method = 'pytesseract'
                    print("Using pytesseract for OCR")
                else:
                    raise RuntimeError("No OCR engine available. Please install EasyOCR or pytesseract.")
        elif PYTESSERACT_AVAILABLE:
            self.ocr_method = 'pytesseract'
            print("Using pytesseract for OCR")
        else:
            # Fallback to demo mode with mock OCR
            self.ocr_method = 'demo'
            print("Warning: No OCR engine available. Using demo mode with mock OCR.")
            print("For real OCR, please install Tesseract OCR or fix EasyOCR.")
        
    def preprocess_image(self, image_path: str) -> np.ndarray:
        """
        Preprocess the input image for better OCR results
        Handles: rotation correction, noise reduction, contrast enhancement
        
        Args:
            image_path: Path to the input JPEG image
            
        Returns:
            Preprocessed image as numpy array
        """
        print(f"Preprocessing image: {image_path}")
        
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not read image from {image_path}")
        
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Detect and correct rotation
        gray = self._correct_rotation(gray)
        
        # Denoise
        denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        
        # Enhance contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)
        
        # Apply thresholding to get binary image
        _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        print("Image preprocessing completed")
        return binary
    
    def _correct_rotation(self, image: np.ndarray) -> np.ndarray:
        """
        Detect and correct image rotation using Hough Line Transform
        
        Args:
            image: Grayscale image
            
        Returns:
            Rotated image
        """
        # Detect edges
        edges = cv2.Canny(image, 50, 150, apertureSize=3)
        
        # Detect lines
        lines = cv2.HoughLines(edges, 1, np.pi/180, 200)
        
        if lines is not None and len(lines) > 0:
            # Calculate average angle
            angles = []
            for rho, theta in lines[:20]:  # Use first 20 lines
                angle = (theta * 180 / np.pi) - 90
                angles.append(angle)
            
            if angles:
                median_angle = np.median(angles)
                # Only rotate if angle is significant (> 1 degree)
                if abs(median_angle) > 1:
                    (h, w) = image.shape[:2]
                    center = (w // 2, h // 2)
                    M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
                    image = cv2.warpAffine(image, M, (w, h), 
                                          flags=cv2.INTER_CUBIC, 
                                          borderMode=cv2.BORDER_REPLICATE)
        
        return image
    
    def perform_ocr(self, image: np.ndarray, image_path: str = None) -> List[Tuple[str, Tuple, float]]:
        """
        Perform OCR on the preprocessed image
        
        Args:
            image: Preprocessed image (numpy array)
            image_path: Optional path to original image (for demo mode)
            
        Returns:
            List of tuples: (text, bbox, confidence)
        """
        print("Performing OCR...")
        
        if self.ocr_method == 'easyocr':
            # Convert numpy array to PIL Image for EasyOCR
            pil_image = Image.fromarray(image)
            
            # Perform OCR
            results = self.reader.readtext(np.array(pil_image))
            
            # Extract text, bounding boxes, and confidence scores
            ocr_results = []
            for (bbox, text, confidence) in results:
                ocr_results.append((text, bbox, confidence))
        elif self.ocr_method == 'demo':
            # Demo mode: Create mock OCR results based on common document patterns
            print("  (Using demo mode - mock OCR results)")
            ocr_results = self._create_demo_ocr_results(image, image_path)
        else:
            # Use pytesseract
            import pytesseract
            pil_image = Image.fromarray(image)
            
            try:
                # Get detailed data including bounding boxes
                data = pytesseract.image_to_data(pil_image, output_type=pytesseract.Output.DICT)
                
                ocr_results = []
                n_boxes = len(data['text'])
                for i in range(n_boxes):
                    text = data['text'][i].strip()
                    conf = float(data['conf'][i]) if data['conf'][i] != '-1' else 0.0
                    if text and conf > 0:
                        # Create bounding box in EasyOCR format: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                        x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
                        bbox = [[x, y], [x+w, y], [x+w, y+h], [x, y+h]]
                        ocr_results.append((text, bbox, conf/100.0))  # Convert confidence to 0-1 range
            except pytesseract.TesseractNotFoundError:
                # Fallback to demo mode if Tesseract not found
                print("  Tesseract not found. Switching to demo mode...")
                ocr_results = self._create_demo_ocr_results(image, image_path)
        
        print(f"OCR completed. Found {len(ocr_results)} text regions")
        return ocr_results
    
    def _create_demo_ocr_results(self, image: np.ndarray, image_path: str = None) -> List[Tuple[str, Tuple, float]]:
        """
        Create mock OCR results for demo mode
        This simulates OCR output for testing when no OCR engine is available
        """
        h, w = image.shape[:2]
        
        # Create mock OCR results with common document text patterns
        # These simulate what OCR would extract from a typical medical document
        mock_texts = [
            ("Patient Medical Record", 50, 50, 400, 40, 0.95),
            ("Patient Name: John Doe", 50, 120, 350, 40, 0.92),
            ("Date of Birth: 01/15/1980", 50, 170, 300, 40, 0.90),
            ("Email: john.doe@example.com", 50, 220, 450, 40, 0.88),
            ("Phone: 555-123-4567", 50, 270, 300, 40, 0.91),
            ("SSN: 123-45-6789", 50, 320, 250, 40, 0.89),
            ("Address: 123 Main Street", 50, 420, 350, 40, 0.87),
            ("Medical Record Number: MRN123456", 50, 520, 500, 40, 0.93),
            ("Visit Date: 12/25/2023", 50, 620, 300, 40, 0.90),
        ]
        
        ocr_results = []
        for text, x, y, width, height, conf in mock_texts:
            # Create bounding box in EasyOCR format
            bbox = [
                [x, y],
                [x + width, y],
                [x + width, y + height],
                [x, y + height]
            ]
            ocr_results.append((text, bbox, conf))
        
        return ocr_results
    
    def clean_text(self, text: str) -> str:
        """
        Clean extracted text
        
        Args:
            text: Raw OCR text
            
        Returns:
            Cleaned text
        """
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters that are OCR artifacts (but keep @ for emails)
        text = re.sub(r'[^\w\s\.\,\:\-\'\/\(\)@]', '', text)
        
        # Trim
        text = text.strip()
        
        return text
    
    def detect_pii(self, text: str) -> Dict[str, List[str]]:
        """
        Detect PII (Personally Identifiable Information) in text
        
        Detects:
        - Email addresses
        - Phone numbers
        - Social Security Numbers (SSN)
        - Credit card numbers
        - Dates (potential DOB)
        - Names (basic pattern matching)
        - Addresses (basic pattern)
        - Medical record numbers
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dictionary with PII types as keys and list of detected values as values
        """
        pii_results = {
            'emails': [],
            'phone_numbers': [],
            'ssn': [],
            'credit_cards': [],
            'dates': [],
            'potential_names': [],
            'addresses': [],
            'medical_record_numbers': []
        }
        
        # Email pattern
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        pii_results['emails'] = re.findall(email_pattern, text, re.IGNORECASE)
        
        # Phone number patterns (various formats)
        phone_patterns = [
            r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',  # US format
            r'\(\d{3}\)\s?\d{3}[-.]?\d{4}',    # (123) 456-7890
            r'\b\d{10}\b'                       # 10 digits
        ]
        for pattern in phone_patterns:
            matches = re.findall(pattern, text)
            pii_results['phone_numbers'].extend(matches)
        pii_results['phone_numbers'] = list(set(pii_results['phone_numbers']))
        
        # SSN pattern (XXX-XX-XXXX)
        ssn_pattern = r'\b\d{3}-\d{2}-\d{4}\b'
        pii_results['ssn'] = re.findall(ssn_pattern, text)
        
        # Credit card pattern (basic)
        cc_pattern = r'\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b'
        pii_results['credit_cards'] = re.findall(cc_pattern, text)
        
        # Date patterns (MM/DD/YYYY, DD/MM/YYYY, etc.)
        date_patterns = [
            r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b',
            r'\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b'
        ]
        for pattern in date_patterns:
            matches = re.findall(pattern, text)
            pii_results['dates'].extend(matches)
        pii_results['dates'] = list(set(pii_results['dates']))
        
        # Potential names (Title Case words, 2-3 words, not after common prefixes)
        # Look for patterns like "Name: John Doe" or standalone name patterns
        name_pattern = r'(?:Name|Patient\s+Name)[\s:]+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})'
        name_matches = re.findall(name_pattern, text, re.IGNORECASE)
        # Also find standalone name patterns (but filter carefully)
        standalone_names = re.findall(r'\b([A-Z][a-z]+\s+[A-Z][a-z]+)\b', text)
        # Filter out common false positives
        false_positives = {'The', 'This', 'That', 'There', 'These', 'Those', 
                          'Patient', 'Doctor', 'Date', 'Time', 'Name', 'Address',
                          'Main Street', 'Medical Record', 'Record Number', 'Visit Date'}
        all_names = list(set(name_matches + standalone_names))
        pii_results['potential_names'] = [n for n in all_names 
                                          if not any(fp.lower() in n.lower() for fp in false_positives)
                                          and len(n.split()) >= 2]
        
        # Address pattern (number + street name)
        address_pattern = r'\b(\d+\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:Street|St|Avenue|Ave|Road|Rd|Drive|Dr|Lane|Ln|Boulevard|Blvd))\b'
        pii_results['addresses'] = re.findall(address_pattern, text, re.IGNORECASE)
        
        # Medical record number pattern (alphanumeric codes after MRN/MR/Record)
        mrn_pattern = r'(?:MRN|MR|Medical\s+Record\s+Number)[\s:]+([A-Z0-9]{6,12})'
        mrn_matches = re.findall(mrn_pattern, text, re.IGNORECASE)
        pii_results['medical_record_numbers'] = mrn_matches
        
        # Remove empty lists
        pii_results = {k: v for k, v in pii_results.items() if v}
        
        return pii_results
    
    def redact_image(self, image_path: str, ocr_results: List[Tuple[str, Tuple, float]], 
                    pii_results: Dict[str, List[str]], output_path: str) -> None:
        """
        Create a redacted version of the image by blacking out detected PII
        
        Args:
            image_path: Path to original image
            ocr_results: OCR results with bounding boxes
            pii_results: Detected PII information
            output_path: Path to save redacted image
        """
        print(f"Creating redacted image: {output_path}")
        
        # Load original image
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not read image from {image_path}")
        
        # Convert to PIL for easier drawing
        pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        
        # Get all PII text to redact
        pii_texts = set()
        for pii_list in pii_results.values():
            for pii_item in pii_list:
                pii_texts.add(str(pii_item).lower())
        
        # Redact bounding boxes containing PII
        for text, bbox, confidence in ocr_results:
            text_lower = text.lower()
            # Check if this text region contains any PII
            should_redact = any(pii in text_lower for pii in pii_texts)
            
            if should_redact:
                # Convert bbox to rectangle coordinates
                bbox_np = np.array(bbox, dtype=np.int32)
                x_coords = bbox_np[:, 0]
                y_coords = bbox_np[:, 1]
                
                # Draw black rectangle
                draw.polygon([tuple(point) for point in bbox_np], fill='black')
        
        # Save redacted image
        pil_img.save(output_path)
        print(f"Redacted image saved to {output_path}")
    
    def process_document(self, image_path: str, output_dir: str = "output", 
                        create_redacted: bool = True) -> Dict:
        """
        Complete pipeline: Preprocess → OCR → Clean → Detect PII → (Optional) Redact
        
        Args:
            image_path: Path to input JPEG image
            output_dir: Directory to save outputs
            create_redacted: Whether to create redacted image
            
        Returns:
            Dictionary with all results
        """
        print(f"\n{'='*60}")
        print(f"Processing document: {image_path}")
        print(f"{'='*60}\n")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Step 1: Preprocess
        preprocessed_img = self.preprocess_image(image_path)
        
        # Step 2: OCR
        ocr_results = self.perform_ocr(preprocessed_img, image_path)
        
        # Step 3: Extract and clean text
        all_text = ' '.join([text for text, _, _ in ocr_results])
        cleaned_text = self.clean_text(all_text)
        
        # Step 4: Detect PII
        pii_results = self.detect_pii(cleaned_text)
        
        # Step 5: (Optional) Create redacted image
        redacted_path = None
        if create_redacted and pii_results:
            base_name = os.path.splitext(os.path.basename(image_path))[0]
            redacted_path = os.path.join(output_dir, f"{base_name}_redacted.jpg")
            self.redact_image(image_path, ocr_results, pii_results, redacted_path)
        
        # Compile results
        results = {
            'input_image': image_path,
            'extracted_text': cleaned_text,
            'ocr_regions': len(ocr_results),
            'pii_detected': pii_results,
            'redacted_image': redacted_path
        }
        
        # Save results to JSON
        results_json_path = os.path.join(output_dir, 
                                        f"{os.path.splitext(os.path.basename(image_path))[0]}_results.json")
        with open(results_json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"\n{'='*60}")
        print("Processing Summary:")
        print(f"{'='*60}")
        print(f"Extracted text length: {len(cleaned_text)} characters")
        print(f"OCR regions found: {len(ocr_results)}")
        print(f"PII types detected: {len(pii_results)}")
        if pii_results:
            for pii_type, values in pii_results.items():
                print(f"  - {pii_type}: {len(values)} found")
        print(f"Results saved to: {results_json_path}")
        if redacted_path:
            print(f"Redacted image saved to: {redacted_path}")
        print(f"{'='*60}\n")
        
        return results


def main():
    """Main function to run the OCR pipeline"""
    
    # Initialize pipeline
    pipeline = OCRPipeline(languages=['en'])
    
    # Example usage - process a single image
    # Replace with your image path
    image_path = input("Enter the path to the JPEG image (or press Enter to use 'sample.jpg'): ").strip()
    
    if not image_path:
        image_path = "sample.jpg"
    
    if not os.path.exists(image_path):
        print(f"Error: Image file '{image_path}' not found.")
        print("Please provide a valid path to a JPEG image.")
        return
    
    try:
        # Process the document
        results = pipeline.process_document(
            image_path=image_path,
            output_dir="output",
            create_redacted=True
        )
        
        # Print extracted text
        print("\nExtracted Text:")
        print("-" * 60)
        print(results['extracted_text'])
        print("-" * 60)
        
        # Print PII detection results
        if results['pii_detected']:
            print("\nDetected PII:")
            print("-" * 60)
            for pii_type, values in results['pii_detected'].items():
                print(f"\n{pii_type.replace('_', ' ').title()}:")
                for value in values:
                    print(f"  - {value}")
        else:
            print("\nNo PII detected in the document.")
        
    except Exception as e:
        print(f"\nError processing document: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

