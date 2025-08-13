#!/usr/bin/env python3
"""
OpenRouter Real OCR Extraction with PDF Image Processing
This approach uses real OCR to extract text from scanned PDFs, then uses OpenRouter models for data extraction
"""

import os
import glob
import pandas as pd
from tqdm import tqdm
import requests
import json
from dotenv import load_dotenv
import re
import base64
from PIL import Image
import io

# === CONFIG ===
load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

PDF_FOLDER = "pdfs"
OCR_EXTRACTION_DIR = "real_ocr_extraction_logs"
os.makedirs(OCR_EXTRACTION_DIR, exist_ok=True)

# Models available on OpenRouter (text-based)
OPENROUTER_MODELS = [
    "openai/gpt-4o",           # Best overall performance
    "anthropic/claude-3-5-sonnet",  # Excellent for structured data
    "anthropic/claude-3-5-haiku",   # Fast and cost-effective
    "meta-llama/llama-3.1-8b-instruct",  # Good fallback
    "mistralai/mistral-7b-instruct"      # Cost-effective
]

TARGET_FIELDS = [
    "Appointment Date", "Name", "Age", "Gender", "Haemoglobin", "WBC", "Platelet Count",
    "Blood group", "HBA1C", "Cholesterol", "Triglyceride", "HsCRP", "Creatinine",
    "(BLOOD UREA NITROGEN) BUN", "Uric Acid", "Calcium", "TSH", "SGOT", "SGPT", "BILIRUBIN",
    "URINE(PUS CELLS)", "ECG", "TMT", "USG"
]

FIELD_SYNONYMS = {
    "Haemoglobin": ["Hemoglobin", "HEMOGLOBIN", "Hb", "HGB", "Haemoglobin"],
    "WBC": ["White Blood Cell Count", "WBC", "TLC", "TOTAL LEUCOCYTE COUNT"],
    "Platelet Count": ["PLT", "Platelet Count", "Platelets"],
    "HBA1C": ["HbA1c", "GLYCOSYLATED HAEMOGLOBIN", "GLYCATED HEMOGLOBIN", "HBA1C"],
    "Cholesterol": ["TOTAL CHOLESTEROL", "Cholesterol"],
    "Triglyceride": ["SERUM TRIGLYCERIDES", "Triglycerides", "TRIGLYCERIDE"],
    "Creatinine": ["SERUM CREATININE", "Creatinine"],
    "Calcium": ["SERUM CALCIUM", "Calcium"],
    "Blood group": ["Blood Group", "Blood Grouping", "BLOOD GROUP", "B POSITIVE", "B NEGATIVE"],
    "SGOT": ["SGOT", "AST", "Aspartate Aminotransferase"],
    "SGPT": ["SGPT", "ALT", "Alanine Aminotransferase"],
    "BILIRUBIN": ["Bilirubin", "Bilirubin Total", "Bilirubin (Total)"],
    "HsCRP": ["HsCRP", "CRP", "C Reactive Protein", "High Sensitivity CRP"],
    "Appointment Date": ["Appointment Date", "Sample Received", "Sample Collection", "Report Date", "Collection Date"],
    "Name": ["Patient Name", "Name", "Name of Patient"],
    "Age": ["Age", "Age/Sex"],
    "Gender": ["Gender", "Sex", "Male", "Female"],
    "URINE(PUS CELLS)": ["Urine Pus Cells", "Pus Cells", "Urine Analysis"],
    "ECG": ["ECG", "Electrocardiogram", "E.C.G"],
    "TMT": ["TMT", "Treadmill Test", "Stress Test"],
    "USG": ["USG", "Ultrasound", "Ultrasound Abdomen", "Impression"]
}

def extract_text_with_real_ocr(pdf_path):
    """Extract text from PDF using real OCR methods"""
    try:
        print(f"  Extracting text from PDF: {os.path.basename(pdf_path)}")
        
        # Method 1: Try PyPDF2 first (for text-based PDFs)
        try:
            import PyPDF2
            text = ""
            with open(pdf_path, "rb") as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page_num in range(len(pdf_reader.pages)):
                    page = pdf_reader.pages[page_num]
                    page_text = page.extract_text()
                    if page_text:
                        text += f"\n--- Page {page_num + 1} ---\n{page_text}\n"
            
            if text.strip():
                print(f"  Successfully extracted {len(text)} characters using PyPDF2")
                return text.strip()
        except Exception as e:
            print(f"  PyPDF2 failed: {e}")
        
        # Method 2: Try pdfplumber
        try:
            import pdfplumber
            text = ""
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    page_text = page.extract_text()
                    if page_text:
                        text += f"\n--- Page {page_num + 1} ---\n{page_text}\n"
            
            if text.strip():
                print(f"  Successfully extracted {len(text)} characters using pdfplumber")
                return text.strip()
        except Exception as e:
            print(f"  pdfplumber failed: {e}")
        
        # Method 3: Try pypdfium2 + pytesseract (for scanned PDFs; no Poppler needed)
        try:
            import pypdfium2 as pdfium
            import pytesseract
            # Allow overriding tesseract path via env var
            import shutil, os as _os
            tesseract_cmd = _os.getenv("TESSERACT_CMD") or shutil.which("tesseract")
            if tesseract_cmd:
                pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
            else:
                print("  WARNING: Tesseract binary not found. Install Tesseract OCR and/or set TESSERACT_CMD in .env")

            doc = pdfium.PdfDocument(pdf_path)
            page_count = len(doc)
            print(f"  Rendering {page_count} pages via pypdfium2 for OCR")

            text = ""
            # Render pages at 200 DPI equivalent scale
            render_scale = 2.0
            for page_index in range(page_count):
                page = doc.get_page(page_index)
                bitmap = page.render(scale=render_scale)
                pil_image = bitmap.to_pil()
                page_text = pytesseract.image_to_string(pil_image)
                if page_text:
                    text += f"\n--- Page {page_index + 1} ---\n{page_text}\n"
                page.close()

            if text.strip():
                print(f"  Successfully extracted {len(text)} characters using pypdfium2+OCR")
                return text.strip()
            else:
                print("  pypdfium2+OCR extracted no text")
        except ImportError as e:
            print(f"  pypdfium2 OCR path unavailable: {e}")
        except Exception as e:
            print(f"  pypdfium2+OCR failed: {e}")

        # Method 4: Try pdf2image + pytesseract (requires Poppler installed)
        try:
            from pdf2image import convert_from_path
            import pytesseract
            
            # Convert PDF to images
            images = convert_from_path(pdf_path, dpi=200)
            print(f"  Converted PDF to {len(images)} images for OCR")
            
            text = ""
            for i, image in enumerate(images):
                # Extract text using OCR
                page_text = pytesseract.image_to_string(image)
                if page_text:
                    text += f"\n--- Page {i+1} ---\n{page_text}\n"
            
            if text.strip():
                print(f"  Successfully extracted {len(text)} characters using OCR")
                return text.strip()
            else:
                print(f"  OCR extracted no text")
                
        except ImportError as e:
            print(f"  OCR dependencies not available for pdf2image path: {e}")
        except Exception as e:
            print(f"  OCR via pdf2image failed: {e}")
        
        # Method 5: Try using existing OCR results if available
        base_name = os.path.splitext(os.path.basename(pdf_path))[0]
        ocr_files = glob.glob(f"ocr_logs/{base_name}*.txt")
        
        if ocr_files:
            with open(ocr_files[0], 'r', encoding='utf-8') as f:
                text = f.read()
            print(f"  Found existing OCR text: {len(text)} characters")
            return text
        
        # If all methods fail, return None
        print(f"  All text extraction methods failed for {os.path.basename(pdf_path)}")
        return None
        
    except Exception as e:
        print(f"Error in OCR extraction: {e}")
        return None

def create_medical_extraction_prompt(target_fields, ocr_text):
    """Create optimized prompt for medical data extraction from OCR text"""
    
    prompt = f"""You are a medical data extraction specialist. Extract the following medical information from the provided medical report OCR text. 

IMPORTANT GUIDELINES:
1. Look for EXACT values and measurements, not ranges or reference values
2. For dates, use the format DD/MM/YYYY or DD-MM-YYYY
3. For names, extract the full patient name
4. For age, extract only the numeric value
5. For gender, use "Male", "Female", or "M"/"F"
6. For blood group, use format like "A POSITIVE", "B NEGATIVE", etc.
7. For medical values, extract the actual test result, not the reference range
8. If a field is not found, leave it empty (don't guess)
9. Look carefully at tables, forms, and structured data
10. Pay attention to headers, labels, and field names
11. Focus on the actual patient data, not reference ranges or normal values
12. Handle OCR errors gracefully - look for similar spellings and variations

TARGET FIELDS TO EXTRACT:
{', '.join(target_fields)}

OCR TEXT FROM MEDICAL REPORT:
{ocr_text}

Please extract the data in JSON format with the exact field names listed above. Only include fields that have actual values found in the document.

Example output format:
{{
  "Appointment Date": "16/07/2025",
  "Name": "Mr. Ashutosh Sharma",
  "Age": "44",
  "Gender": "Male",
  "Haemoglobin": "13.2",
  "WBC": "7.2",
  "Platelet Count": "2.25",
  "Blood group": "B POSITIVE",
  "HBA1C": "6.70",
  "Cholesterol": "180",
  "Triglyceride": "200",
  "HsCRP": "0.50",
  "Creatinine": "0.94",
  "(BLOOD UREA NITROGEN) BUN": "7.4",
  "Uric Acid": "7.4",
  "Calcium": "8.8",
  "TSH": "1.18",
  "SGOT": "31",
  "SGPT": "49",
  "BILIRUBIN": "0.71",
  "URINE(PUS CELLS)": "0-2",
  "ECG": "Sinus arrhythmia",
  "TMT": "Negative for provocable myocardial ischemia",
  "USG": "Grade II fatty liver"
}}

JSON OUTPUT:"""

    return prompt

def call_openrouter_with_text(ocr_text, target_fields, model):
    """Call OpenRouter API with OCR text input"""
    if not OPENROUTER_API_KEY:
        print(f"  OpenRouter API key not found")
        return None
    
    prompt = create_medical_extraction_prompt(target_fields, ocr_text)
    
    url = "https://openrouter.ai/api/v1/chat/completions"
    
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:5000",
        "X-Title": "PDF Medical Extraction"
    }
    
    data = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You are a medical data extraction specialist. Extract precise medical values from reports. Return only valid JSON."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0.1,
        "max_tokens": 2000
    }
    
    try:
        response = requests.post(url, headers=headers, json=data, timeout=120)
        
        if response.status_code == 200:
            result = response.json()
            if "choices" in result and result["choices"]:
                content = result["choices"][0]["message"]["content"]
                
                # Try to extract JSON from the response
                try:
                    json_match = re.search(r'\{.*\}', content, re.DOTALL)
                    if json_match:
                        extracted_json = json.loads(json_match.group())
                        return extracted_json
                    else:
                        print(f"  WARNING: No JSON found in {model} response")
                        return None
                except json.JSONDecodeError as e:
                    print(f"  ERROR: Failed to parse {model} JSON response: {e}")
                    return None
            else:
                print(f"  ERROR: Unexpected {model} response format")
                return None
        else:
            print(f"  ERROR: {model} API call failed: {response.status_code}")
            print(f"  Response: {response.text}")
            return None
            
    except Exception as e:
        print(f"  ERROR: {model} API call failed: {e}")
        return None

def call_models_in_order(ocr_text, target_fields):
    """Try multiple models in order of preference"""
    
    for model in OPENROUTER_MODELS:
        print(f"  Trying {model}...")
        try:
            result = call_openrouter_with_text(ocr_text, target_fields, model)
            
            if result:
                # Check if we got meaningful results
                filled_fields = sum(1 for v in result.values() if v and str(v).strip())
                if filled_fields >= 3:  # At least 3 fields filled
                    print(f"  Success with {model}: {filled_fields} fields extracted")
                    return result, model
                else:
                    print(f"  Model {model} returned only {filled_fields} fields, trying next...")
            else:
                print(f"  Model {model} returned no result, trying next...")
                
        except Exception as e:
            print(f"  Model {model} failed: {e}")
            continue
    
    print("  All models failed, returning empty result")
    return {}, ""

def clean_value(value, field_name):
    """Enhanced value cleaning for medical data"""
    if not value or str(value).strip() == "":
        return ""
    
    value = str(value).strip()
    
    # Remove common artifacts
    value = re.sub(r'^\s*[-_]\s*$', '', value)  # Remove lone dashes/underscores
    value = re.sub(r'^\s*[.]\s*$', '', value)   # Remove lone periods
    
    # Clean up specific field types
    if field_name in ["Age", "Haemoglobin", "WBC", "Platelet Count", "HBA1C", "Cholesterol", 
                      "Triglyceride", "HsCRP", "Creatinine", "(BLOOD UREA NITROGEN) BUN", 
                      "Uric Acid", "Calcium", "TSH", "SGOT", "SGPT", "BILIRUBIN"]:
        # Extract numeric values
        numeric_match = re.search(r'(\d+\.?\d*)', value)
        if numeric_match:
            return numeric_match.group(1)
    
    elif field_name == "Gender":
        # Standardize gender values with simple heuristics
        value_lower = value.lower()
        if value_lower in ["m", "male", "man"]:
            return "Male"
        if value_lower in ["f", "female", "woman"]:
            return "Female"
        # If uncertain, keep as-is; we'll try to infer from name later
        return value.title()
    
    elif field_name == "Blood group":
        # Standardize blood group to formats like "A Positive", "AB Negative"
        v = re.sub(r"\s+", " ", str(value).strip()).upper()
        # Patterns like A+, O-
        m = re.match(r'^(A|B|AB|O)\s*([+-])$', v)
        if m:
            group, sign = m.groups()
            return f"{group} {'Positive' if sign == '+' else 'Negative'}"
        # Patterns like A POSITIVE, AB NEGATIVE
        m = re.match(r'^(A|B|AB|O)\s*POSITIVE$', v)
        if m:
            return f"{m.group(1)} Positive"
        m = re.match(r'^(A|B|AB|O)\s*NEGATIVE$', v)
        if m:
            return f"{m.group(1)} Negative"
        # Patterns like APOSITIVE, BNEGATIVE
        m = re.match(r'^(A|B|AB|O)POSITIVE$', v)
        if m:
            return f"{m.group(1)} Positive"
        m = re.match(r'^(A|B|AB|O)NEGATIVE$', v)
        if m:
            return f"{m.group(1)} Negative"
        # Handle RH POSITIVE/NEGATIVE
        m = re.match(r'^RH\s*(POSITIVE|NEGATIVE)$', v)
        if m:
            return f"RH {'Positive' if m.group(1) == 'POSITIVE' else 'Negative'}"
        return value
    
    return value

def normalize_fields(fields):
    """Normalize extracted fields and apply cross-field heuristics"""
    normalized = {}
    for field, value in fields.items():
        normalized[field] = clean_value(value, field)

    # Cross-field heuristic: infer Gender from honorific in Name if needed
    name_value = str(normalized.get("Name", ""))
    gender_value = normalized.get("Gender", "")
    name_lower = name_value.lower()
    honorific_female = any(token in name_lower for token in ["mrs", "ms.", "ms ", "miss", "smt", "kumari", "mrs."])
    honorific_male = any(token in name_lower for token in ["mr.", "mr ", "shri "])

    if honorific_female:
        normalized["Gender"] = "Female"
    elif honorific_male and (not gender_value or gender_value not in ["Male", "Female"]):
        normalized["Gender"] = "Male"

    return normalized

def sheet_row_for_fields(fname, fields, model_used):
    row = {"__filename__": fname, "__model_used__": model_used}
    for k in TARGET_FIELDS:
        value = fields.get(k, "")
        row[k] = value
    
    important = ["Haemoglobin", "WBC", "Platelet Count", "Name", "Age"]
    num_filled = sum(1 for k in important if row[k])
    row["__review_flag__"] = "" if num_filled >= 2 else "REVIEW"
    return row

if __name__ == "__main__":
    pdf_files = sorted(glob.glob(f"{PDF_FOLDER}/*.pdf"))
    print(f"Found {len(pdf_files)} PDFs.")
    
    if not pdf_files:
        print("No PDF files found in the pdfs folder!")
        exit(1)
    
    # Check if OpenRouter API key is available
    if not OPENROUTER_API_KEY:
        print("❌ OPENROUTER_API_KEY not found in environment variables")
        print("Please add it to your .env file")
        exit(1)
    
    print(f"Using OpenRouter with {len(OPENROUTER_MODELS)} models:")
    for model in OPENROUTER_MODELS:
        print(f"  - {model}")
    
    out_rows = []
    
    for pdf_path in tqdm(pdf_files, desc="Processing PDFs with real OCR extraction"):
        fname = os.path.basename(pdf_path)
        print(f"\n=== {fname} ===")
        
        # Extract text using real OCR
        ocr_text = extract_text_with_real_ocr(pdf_path)
        if not ocr_text:
            print(f"  ERROR: Failed to extract text from PDF {fname}")
            # Add empty row for failed extraction
            row = sheet_row_for_fields(fname, {}, "failed_extraction")
            out_rows.append(row)
            continue
        
        # Save extracted OCR text for debugging
        text_fn = os.path.join(OCR_EXTRACTION_DIR, f"{os.path.splitext(fname)[0]}.txt")
        with open(text_fn, "w", encoding="utf-8") as f:
            f.write(ocr_text)
        print(f"  Extracted {len(ocr_text)} characters of OCR text")
        
        # Try model extraction
        fields, model_used = call_models_in_order(ocr_text, TARGET_FIELDS)
        
        if fields:
            # Clean and normalize the extracted fields
            fields = normalize_fields(fields)
            
            # Save the raw extraction result
            extraction_fn = os.path.join(OCR_EXTRACTION_DIR, f"{os.path.splitext(fname)[0]}_{model_used.replace('/', '_')}.json")
            with open(extraction_fn, "w", encoding="utf-8") as f:
                json.dump(fields, f, indent=2)
            print(f"  Saved extraction result to {extraction_fn}")
            
            # Create row for Excel
            row = sheet_row_for_fields(fname, fields, model_used)
            print(f"  Final row: {row}")
            out_rows.append(row)
        else:
            print(f"  ERROR: No extraction result for {fname}")
            # Add empty row
            row = sheet_row_for_fields(fname, {}, "failed")
            out_rows.append(row)
    
    # Write results to Excel
    print("\nWriting results to openrouter_real_ocr_extraction_results.xlsx ...")
    columns = ["__filename__", "__model_used__"] + TARGET_FIELDS + ["__review_flag__"]
    df = pd.DataFrame(out_rows, columns=columns)
    df.to_excel("openrouter_real_ocr_extraction_results.xlsx", index=False)
    print("All done. See: openrouter_real_ocr_extraction_results.xlsx")
    
    # Print summary
    total_files = len(out_rows)
    successful_extractions = sum(1 for row in out_rows if row["__model_used__"] not in ["failed", "failed_extraction", ""])
    review_needed = sum(1 for row in out_rows if row["__review_flag__"] == "REVIEW")
    failed_extractions = sum(1 for row in out_rows if row["__model_used__"] == "failed_extraction")
    
    print(f"\n=== SUMMARY ===")
    print(f"Total files processed: {total_files}")
    print(f"Successful extractions: {successful_extractions}")
    print(f"Failed text extractions: {failed_extractions}")
    print(f"Failed LLM extractions: {total_files - successful_extractions - failed_extractions}")
    print(f"Files needing review: {review_needed}")
    if total_files > 0:
        print(f"Success rate: {successful_extractions/total_files*100:.1f}%")
    else:
        print("Success rate: N/A (no files processed)")
    
    # Show which models were used
    model_usage = {}
    for row in out_rows:
        model = row["__model_used__"]
        if model not in ["failed", "failed_extraction", ""]:
            model_usage[model] = model_usage.get(model, 0) + 1
    
    if model_usage:
        print(f"\n=== MODEL USAGE ===")
        for model, count in model_usage.items():
            print(f"{model}: {count} files")
