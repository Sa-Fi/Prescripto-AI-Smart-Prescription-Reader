**AI-Powered Prescription Extraction and Medical Explanation System**

MediScan AI is a Streamlit-based application that helps extract structured information from doctor prescription images. It combines image preprocessing, Tesseract OCR, and Gemini Vision to identify prescription details and present them in an organized format. It can also provide Bangla explanations of extracted diagnoses, medicines, and medical tests.

> **Important medical notice:** MediScan AI is an assistive information-extraction tool, not a medical diagnosis system. Handwritten prescriptions can be difficult to read, and OCR or AI may make mistakes. Always verify medicine names, strengths, dosage, frequency, and instructions with a qualified doctor or pharmacist before taking any medicine.

## Features

- Upload prescription images (JPG, JPEG, PNG).
- Preview the uploaded prescription.
- Preprocess images using OpenCV to support OCR.
- Extract text using Tesseract OCR.
- Analyze the original prescription image with Gemini Vision.
- Extract structured prescription information, including:
  - Patient details
  - Doctor details
  - Diagnosis
  - Medicine name, strength, dosage, frequency, duration, and instructions
  - Medical tests
  - Additional instructions
  - Unclear or uncertain information
- Display explanations in Bangla for diagnoses, medicines, and tests where available.
- Flag uncertain medicine information for manual review.
- Download extracted data as JSON.
- Download medicine and test information as CSV.
- Save processed prescriptions in a local SQLite database.
- View previous records in the Prescription History section.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web application interface |
| Google Gemini API (`google-genai`) | Vision-based prescription analysis and explanation |
| Tesseract OCR | Text recognition |
| `pytesseract` | Python interface for Tesseract |
| OpenCV | Image preprocessing |
| Pydantic | Structured data validation |
| Pillow | Image loading and handling |
| Pandas | Tabular data and CSV export |
| SQLite | Local prescription history |

## Project Structure

```text
MediScanAi/
│
├── app.py
├── requirements.txt
├── README.md
├── .streamlit/
│   └── secrets.toml
│
└── data/
    └── prescriptions.db   # Created by the application
```

The SQLite database is created locally when the application saves prescription records. Do not commit API keys, private prescription images, or patient information to a public repository.

## Requirements

- Python 3.10 or a compatible Python version supported by the installed packages
- A Google Gemini API key with access to a vision-capable model
- Tesseract OCR installed on your computer
- Windows, macOS, or Linux

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/MediScanAi.git](https://github.com/Sa-Fi/Prescripto-AI-Smart-Prescription-Reader
cd MediScanAi
```

If you have not uploaded the project to GitHub yet, create the repository and replace the URL above with your repository URL.

### 2. Create and activate a virtual environment

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Python dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Tesseract OCR Setup

Tesseract is a separate application. Installing the Python package `pytesseract` does not install the Tesseract OCR engine itself.

1. Install Tesseract OCR for your operating system.
2. Make sure the Tesseract executable is accessible.
3. If Windows cannot find Tesseract automatically, set its full path in `app.py`, immediately after importing `pytesseract`.

Example for this local setup:

```python
import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"F:\OCR\tesseract.exe"
```

Change the path to match the location on your own computer. Do not copy this example path unless Tesseract is actually installed there.

You can test the executable from your activated virtual environment:

```bash
python -c "import pytesseract; pytesseract.pytesseract.tesseract_cmd = r'F:\OCR\tesseract.exe'; print(pytesseract.get_tesseract_version())"
```

If Tesseract is already available through your system PATH, the explicit path setting may not be necessary.

## Configure the Gemini API Key

Create a file named `secrets.toml` inside the `.streamlit` folder:

```text
.streamlit/
└── secrets.toml
```

Add your API key:

```toml
GOOGLE_API_KEY = "YOUR_GEMINI_API_KEY"
```

Keep this key private. Never upload `secrets.toml` to GitHub. Add it to `.gitignore`:

```gitignore
.streamlit/secrets.toml
venv/
__pycache__/
*.pyc
data/
.env
```

If your application reads the API key from an environment variable instead, configure `GOOGLE_API_KEY` in your environment or deployment platform's secret settings.

## Run the Application

With the virtual environment activated, run:

```bash
python -m streamlit run app.py
```

Streamlit will show a local URL in the terminal. Open that URL in your browser.

## How It Works

1. **Upload:** The user uploads a prescription image.
2. **Preprocessing:** OpenCV prepares the image for text recognition.
3. **OCR:** Tesseract attempts to extract visible text from the processed image.
4. **Vision analysis:** Gemini Vision analyzes the original image to interpret the prescription.
5. **Structured extraction:** The model returns prescription fields in a structured format validated with Pydantic.
6. **Medical explanations:** The application requests educational explanations for the extracted diagnosis, medicines, and tests. Unclear items should remain flagged rather than guessed.
7. **Results and reports:** The application displays the extracted information and offers JSON and CSV downloads.
8. **History:** Processed records are saved in a local SQLite database for later review.

## Data and Privacy

- Prescription records are stored in the local SQLite database under `data/`.
- The uploaded image and extracted information may be sent to the configured Gemini API for analysis.
- Do not upload real patient information to a public repository or share it without appropriate permission.
- Review the privacy and data-handling terms of the services you use.
- For a public deployment, configure secrets securely and review applicable healthcare privacy requirements before processing real patient data.

## Limitations

- Handwriting, image quality, shadows, blur, stamps, and overlapping text can affect extraction accuracy.
- OCR and AI may misread medicine names, strengths, or dosage instructions.
- A medicine's active ingredient or purpose may not be identifiable with confidence from its name alone.
- Model output can be incomplete or incorrect.
- The application does not replace a doctor, pharmacist, laboratory, or professional medical advice.

## Troubleshooting

### Tesseract is not installed or not in PATH

Install the Tesseract OCR engine and set the correct executable path in `app.py`. See the Tesseract setup section above.

### Gemini API key error

- Check that `.streamlit/secrets.toml` exists.
- Confirm the key name is exactly `GOOGLE_API_KEY`.
- Check that the API key is valid and has access to the configured model.
- Restart the Streamlit application after changing secrets.

### Gemini model unavailable

Use a vision-capable Gemini model that is currently available to your API account. Update the model name in `app.py` if necessary.

### Streamlit command is not recognized

Run Streamlit through Python:

```bash
python -m streamlit run app.py
```

## Future Improvements

- Add user authentication and role-based access.
- Add support for more languages and prescription formats.
- Improve image quality checks and OCR confidence reporting.
- Add stronger validation and review workflows for medicine details.
- Add secure cloud storage and deployment options.
- Add audit logs and configurable data-retention controls.

## Author

**Md. Safi Ullah**

AI / ML Engineering | Python | Computer Vision | Generative AI

## License

Choose and add an appropriate open-source license before distributing this project publicly. If no license is included, the project should not be assumed to be open for reuse.
"""

output_path = "/mnt/data/README.md"
pypandoc.convert_text(readme, "md", format="md", outputfile=output_path, extra_args=["--standalone"])
print(f"Created: {output_path}")
