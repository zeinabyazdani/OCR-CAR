"""FastAPI app: upload card photos, get the extracted fields as an Excel file."""
import io

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from starlette.concurrency import run_in_threadpool

from extractor import COLUMNS, extract_card

app = FastAPI(title="Vehicle Card OCR")

PAGE = """<!doctype html>
<html lang="fa" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>استخراج مشخصات کارت خودرو</title>
<style>
  body { font-family: Tahoma, sans-serif; background:#f4f6f8; margin:0; }
  main { max-width:520px; margin:60px auto; background:#fff; padding:28px;
         border-radius:12px; box-shadow:0 2px 12px rgba(0,0,0,.08); }
  h1 { font-size:20px; margin-top:0; }
  .drop { border:2px dashed #9aa5b1; border-radius:10px; padding:28px; text-align:center;
          cursor:pointer; color:#52606d; }
  .drop.over { background:#eef4ff; border-color:#3b82f6; }
  ul { padding-right:18px; color:#323f4b; font-size:14px; }
  button { width:100%; margin-top:16px; padding:12px; border:0; border-radius:8px;
           background:#2563eb; color:#fff; font-size:16px; cursor:pointer; }
  button:disabled { background:#9aa5b1; cursor:default; }
  #msg { margin-top:12px; font-size:14px; }
  .err { color:#b91c1c; }
</style>
</head>
<body>
<main>
  <h1>استخراج مشخصات کارت خودرو</h1>
  <p>عکس پشت و روی کارت را (هر دو یا یکی) آپلود کنید تا فایل اکسل دریافت کنید.</p>
  <label class="drop" id="drop">
    برای انتخاب عکس کلیک کنید یا فایل‌ها را اینجا بکشید
    <input id="file" type="file" accept="image/*" multiple hidden>
  </label>
  <ul id="list"></ul>
  <button id="go" disabled>استخراج و دانلود اکسل</button>
  <div id="msg"></div>
</main>
<script>
const file = document.getElementById('file'), drop = document.getElementById('drop'),
      list = document.getElementById('list'), go = document.getElementById('go'),
      msg = document.getElementById('msg');
let files = [];

function setFiles(fl) {
  files = [...fl];
  list.innerHTML = files.map(f => '<li>' + f.name + '</li>').join('');
  go.disabled = files.length === 0;
}
file.onchange = () => setFiles(file.files);
drop.ondragover = e => { e.preventDefault(); drop.classList.add('over'); };
drop.ondragleave = () => drop.classList.remove('over');
drop.ondrop = e => { e.preventDefault(); drop.classList.remove('over'); setFiles(e.dataTransfer.files); };

go.onclick = async () => {
  go.disabled = true; msg.className = ''; msg.textContent = 'در حال پردازش... (بار اول چند ثانیه طول می‌کشد)';
  const fd = new FormData();
  files.forEach(f => fd.append('files', f));
  try {
    const r = await fetch('/extract', { method: 'POST', body: fd });
    if (!r.ok) throw new Error((await r.json()).detail || 'خطا');
    const url = URL.createObjectURL(await r.blob());
    const a = document.createElement('a');
    a.href = url; a.download = 'vehicle_card.xlsx'; a.click();
    URL.revokeObjectURL(url);
    msg.textContent = 'فایل اکسل دانلود شد.';
  } catch (e) {
    msg.className = 'err'; msg.textContent = e.message;
  }
  go.disabled = false;
};
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    """Upload page."""
    return PAGE


@app.post("/debug")
async def debug(files: list[UploadFile] = File(...)):
    """Raw result plus what was read in every row, for troubleshooting (use /docs or curl)."""
    blobs = [await f.read() for f in files]
    data = await run_in_threadpool(extract_card, blobs, True)
    return JSONResponse(data)


@app.post("/extract")
async def extract(files: list[UploadFile] = File(...)):
    """Run OCR on the uploaded image(s) and return an .xlsx with one row."""
    blobs = [await f.read() for f in files]
    if not blobs:
        raise HTTPException(400, "فایلی ارسال نشد")
    try:
        data = await run_in_threadpool(extract_card, blobs)  # OCR is CPU-heavy: keep the event loop free
    except Exception as e:
        raise HTTPException(500, f"خطا در پردازش: {e}")

    wb = Workbook()
    ws = wb.active
    ws.title = "مشخصات"
    ws.sheet_view.rightToLeft = True
    ws.append([title for _, title in COLUMNS])
    ws.append([data.get(key, "") for key, _ in COLUMNS])
    for cell in ws[1]:
        cell.font = Font(bold=True)
    for col in ws.columns:
        ws.column_dimensions[col[0].column_letter].width = 24
        for c in col:
            c.alignment = Alignment(horizontal="center", vertical="center")
            if c.row == 2:
                c.number_format = "@"  # text format keeps the leading zero of the national ID

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": 'attachment; filename="vehicle_card.xlsx"'},
    )
