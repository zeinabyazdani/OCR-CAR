# Vehicle Card OCR

Upload photos of an Iranian vehicle card (front, back, or both) and download the extracted fields as an Excel file.

Extracted fields: owner name, national ID, father's name, plate, VIN, type, make, model type, year, capacity, fuel, color, engine number, chassis number, body number and serial number. Persian digits are converted to Latin, and the national ID and VIN are validated (a warning column lists anything suspicious).

## How it works

1. **Input** – one or more images. Front and back can be uploaded separately, or together in one image (stacked or side by side); the app splits them and detects which side is which.
2. **Detection** – EasyOCR finds the text boxes.
3. **Recognition** – each field is read on its own with settings suited to it (English model and character allowlists for codes, digit rules for the year, word lists for fuel and make).
4. **Layout rules** – the card layout is fixed, so rows are keyed by position instead of trusting OCR to read the labels.
5. **Output** – a one-row `.xlsx` file.

## Project structure

```
app.py            FastAPI app: upload page, /extract (Excel), /debug (raw rows)
extractor.py      OCR pipeline and field parsing
requirements.txt
```

## Setup

```bash
cd car-ocr
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

If PyPI is slow or unreachable, use a mirror and a longer timeout:

```bash
pip install -r requirements.txt --default-timeout=120 -i https://mirrors.aliyun.com/pypi/simple/
```

## Run

```bash
uvicorn app:app --reload
```

Open <http://127.0.0.1:8000>, choose the card image(s) and click the button to download the Excel file.

The first request is slow: EasyOCR downloads its models on first use (internet required) and runs on CPU.

## Debug mode

`POST /debug` returns the extracted fields plus what was read in every row of the card, which makes it easy to see where a field went wrong:

```bash
curl -F "files=@card.jpg" http://127.0.0.1:8000/debug | python -m json.tool --no-ensure-ascii > debug.json
```
