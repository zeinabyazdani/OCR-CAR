"""Field extraction for Iranian vehicle cards (front and back).

Approach: EasyOCR is used for *text-box detection* only (that part is reliable). Each
field is then recognised separately with settings tuned for it:
  - Latin codes (chassis, engine, VIN, type) -> English model + character allowlist
  - Persian digits (model year)              -> digit allowlist + range rules
  - fuel and make                            -> snapped to lists of known words
The layout is fixed, so rows are keyed by position (right-aligned label column and a
known row order) instead of relying on the OCR reading the labels correctly.
"""
import difflib
import re

import cv2
import numpy as np

# --------------------------------------------------------------------------- constants
FA2EN = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
AR2FA = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ۀ": "ه", "ة": "ه"})  # Arabic -> Persian letters
DIGITS = "0123456789۰۱۲۳۴۵۶۷۸۹"
ALNUM = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
PLATE_LETTERS = "ابپتثجدزسشصطعفقکگلمنوهیژالف"

# (key, Excel column title)
COLUMNS = [
    ("owner", "نام و نام خانوادگی مالک"),
    ("national_id", "کد ملی"),
    ("father", "نام پدر"),
    ("plate", "شماره پلاک"),
    ("vin", "VIN"),
    ("type", "نوع"),
    ("make", "سیستم"),
    ("model_type", "تیپ"),
    ("year", "مدل"),
    ("capacity", "ظرفیت"),
    ("fuel", "سوخت"),
    ("color", "رنگ"),
    ("engine_no", "شماره موتور"),
    ("chassis_no", "شماره شاسی"),
    ("body_no", "شماره اتاق"),
    ("serial_no", "شماره مسلسل"),
    ("warnings", "هشدارها"),
]

# The back of the card always lists its fields in this order, top to bottom.
BACK_ORDER = ["type", "make", "model_type", "year", "capacity",
              "fuel", "color", "engine_no", "chassis_no", "body_no"]
BACK_WORDS = {"نوع": "type", "سیستم": "make", "تیپ": "model_type", "مدل": "year",
              "ظرفیت": "capacity", "سوخت": "fuel", "رنگ": "color",
              "موتور": "engine_no", "شاسی": "chassis_no", "اتاق": "body_no"}

# Approximate label width as a fraction of image width. Used to cut the label off when the
# detector merges label and value into one box.
LABEL_W = {"type": 0.045, "make": 0.06, "model_type": 0.045, "year": 0.045, "capacity": 0.07,
           "fuel": 0.06, "color": 0.05, "engine_no": 0.065, "chassis_no": 0.055, "body_no": 0.055}

# Minimum plausible length of each Latin code; shorter reads are retried.
MIN_LEN = {"model_type": 3, "engine_no": 6, "chassis_no": 10, "body_no": 0}

FUELS = ["بنزین", "گازوئیل", "دوگانه‌سوز", "گاز", "برقی", "هیبریدی"]
MAKES = ["سایپا", "ایران خودرو", "پژو", "پراید", "سمند", "تیبا", "کیا", "هیوندای",
         "رنو", "مزدا", "تویوتا", "نیسان", "چری", "جک", "ام وی ام", "بهمن موتور",
         "مدیران خودرو", "کرمان موتور", "دنا", "سیتروئن", "ام جی", "ب ام و", "بنز"]

# Words used to score which side of the card an image shows.
BACK_SIDE_WORDS = ["نوع", "سیستم", "تیپ", "مدل", "ظرفیت", "سوخت", "رنگ", "موتور", "شاسی", "اتاق"]
FRONT_SIDE_WORDS = ["مشخصات", "مالک", "ملی", "پدر", "نماینده", "سازمان", "پلاک", "شناسایی", "VIN"]

# Front side: label words, keywords per row, and the fixed order of the right-aligned rows.
OWNER_WORDS = ["مشخصات", "مالک", "حقیقی", "حقوقی"]
FATHER_WORDS = ["نام", "پدر", "نماینده", "سازمان"]
FRONT_ORDER = ["owner", "national", "father", "plate"]
FRONT_KW = {"plate": ("پلاک",), "owner": ("مالک", "مشخصات"),
            "father": ("پدر", "سازمان", "نماینده"), "national": ("ملی",)}

# --------------------------------------------------------------------------- OCR readers
_fa = _en = None


def get_readers():
    """Lazily load the EasyOCR readers: fa = Persian+English, en = English only
    (the English-only model reads Latin codes more accurately)."""
    global _fa, _en
    if _fa is None:
        import easyocr
        _fa = easyocr.Reader(["fa", "en"], gpu=False)
        _en = easyocr.Reader(["en"], gpu=False)
    return _fa, _en


# --------------------------------------------------------------------------- helpers
def norm(text):
    """Normalise for matching: Persian digits/letters, no spaces or colons."""
    t = text.translate(FA2EN).translate(AR2FA)
    return re.sub(r"[\s:：]", "", t)


def clean_fa(text):
    """Clean recognised Persian text: drop diacritics, unify letters/digits and dashes."""
    text = re.sub(r"[\u064B-\u065F\u0670]", "", text)
    text = text.translate(FA2EN).translate(AR2FA)
    text = re.sub(r"\s*-\s*", "-", text)
    return re.sub(r"\s+", " ", text).strip(" -:")


def decode(blob):
    """Decode image bytes; upscale narrow images so text is large enough for OCR."""
    img = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("فایل، تصویر معتبر نیست")
    h, w = img.shape[:2]
    if w < 900:
        img = cv2.resize(img, None, fx=1400 / w, fy=1400 / w, interpolation=cv2.INTER_CUBIC)
    return img


def _find_gap(blank, n, min_frac):
    """Longest blank run in the middle part [25%, 75%] of an axis, or None if it is
    shorter than min_frac of the axis length."""
    best, best_len, start = None, 0, None
    for i in range(int(n * 0.25), int(n * 0.75)):
        if blank[i]:
            start = i if start is None else start
            if i - start + 1 > best_len:
                best_len, best = i - start + 1, (start, i)
        else:
            start = None
    return best if best and best_len >= min_frac * n else None


def split_sides(img):
    """Split one image holding both card sides, stacked (white horizontal band) or side by
    side (white vertical band). Aspect-ratio guards keep a single card from being cut."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if h > 0.9 * w:  # stacked
        blank = (gray.mean(axis=1) > 235) & (gray.std(axis=1) < 12)
        gap = _find_gap(blank, h, 0.05)
        if gap:
            mid = (gap[0] + gap[1]) // 2
            return [img[:mid], img[mid:]]
    elif w > 2.3 * h:  # side by side
        blank = (gray.mean(axis=0) > 235) & (gray.std(axis=0) < 12)
        gap = _find_gap(blank, w, 0.03)
        if gap:
            mid = (gap[0] + gap[1]) // 2
            return [img[:, :mid], img[:, mid:]]
    return [img]


def detect_boxes(img):
    """Text boxes as (x0, x1, y0, y1), clipped to the image."""
    fa, _ = get_readers()
    hl, fl = fa.detect(img, width_ths=0.3, add_margin=0.1)
    h, w = img.shape[:2]
    raw = [tuple(b) for b in hl[0]]
    for poly in fl[0]:  # free-form quads -> bounding rectangles
        xs, ys = [p[0] for p in poly], [p[1] for p in poly]
        raw.append((min(xs), max(xs), min(ys), max(ys)))
    out = []
    for x0, x1, y0, y1 in raw:
        x0, x1, y0, y1 = max(0, int(x0)), min(w, int(x1)), max(0, int(y0)), min(h, int(y1))
        if x1 - x0 > 8 and y1 - y0 > 8:
            out.append((x0, x1, y0, y1))
    return out


def group_rows(boxes):
    """Group boxes into rows by vertical centre. Each row is ordered right to left."""
    if not boxes:
        return []
    tol = 0.6 * float(np.median([b[3] - b[2] for b in boxes]))
    rows = []
    for b in sorted(boxes, key=lambda b: (b[2] + b[3]) / 2):
        yc = (b[2] + b[3]) / 2
        if rows and abs(yc - np.mean([(r[2] + r[3]) / 2 for r in rows[-1]])) <= tol:
            rows[-1].append(b)
        else:
            rows.append([b])
    return [sorted(r, key=lambda b: -b[1]) for r in rows]


def union(boxes):
    """Bounding box of several boxes."""
    return (min(b[0] for b in boxes), max(b[1] for b in boxes),
            min(b[2] for b in boxes), max(b[3] for b in boxes))


def chain_from_right(boxes, max_gap):
    """Keep the right-most box plus every box connected to it by gaps <= max_gap.
    Drops stray marks further left (e.g. the faint watermark printed on the card)."""
    boxes = sorted(boxes, key=lambda b: -b[1])
    chain = boxes[:1]
    for b in boxes[1:]:
        if chain[-1][0] - b[1] <= max_gap:
            chain.append(b)
        else:
            break
    return chain


def read_box(img, box, reader, allowlist=None, pad=4, pad_left=None):
    """Recognise a single region, optionally restricted to an allowlist of characters.
    pad_left overrides only the left margin (thin glyphs such as the digit 1 get clipped)."""
    h, w = img.shape[:2]
    x0, x1, y0, y1 = box
    pl = pad if pad_left is None else pad_left
    region = [max(0, x0 - pl), min(w, x1 + pad), max(0, y0 - pad), min(h, y1 + pad)]
    kw = {"allowlist": allowlist} if allowlist else {}
    out = reader.recognize(img, horizontal_list=[region], free_list=[], detail=0, **kw)
    return " ".join(out).strip()


def snap(text, lexicon, cutoff=0.7):
    """Replace text by the closest word of a lexicon, if one is close enough."""
    m = difflib.get_close_matches(text.strip(), lexicon, n=1, cutoff=cutoff)
    return m[0] if m else text.strip()


def national_id_ok(code):
    """Iranian national ID checksum."""
    if not re.fullmatch(r"\d{10}", code) or len(set(code)) == 1:
        return False
    s = sum(int(code[i]) * (10 - i) for i in range(9)) % 11
    return int(code[9]) == (s if s < 2 else 11 - s)


def side_margin(img):
    """Score for "this is the back": (#back labels found) - (#front labels found) + geometry.
    Matching is fuzzy because OCR garbles words (e.g. "شاسی" -> "ناسی")."""
    fa, _ = get_readers()
    text = clean_fa(" ".join(fa.readtext(img, detail=0)))
    toks = [norm(t) for t in re.split(r"[\s:/()\-|]+", text)]
    toks = [t for t in toks if len(t) >= 2]

    def hits(words):
        ref = [norm(x) for x in words]
        got = set()
        for t in toks:
            m = difflib.get_close_matches(t, ref, n=1, cutoff=0.67)
            if m:
                got.add(m[0])
        return len(got)

    margin = hits(BACK_SIDE_WORDS) - hits(FRONT_SIDE_WORDS)
    # A column of >= 8 boxes sharing the same right edge is the back's label column.
    w = img.shape[1]
    xs = [bx[1] for bx in detect_boxes(img) if (bx[3] - bx[2]) <= 1.5 * (bx[1] - bx[0])]
    if xs and max(sum(abs(x - c) <= 0.02 * w for x in xs) for c in xs) >= 8:
        margin += 1
    return margin


# --------------------------------------------------------------------------- back side
def read_serial(img):
    """The serial number is printed vertically along the left edge: rotate that strip
    upright and read digits only."""
    _, en = get_readers()
    w = img.shape[1]
    for right_edge in (0.15, 0.22):
        strip = cv2.rotate(img[:, :int(w * right_edge)], cv2.ROTATE_90_CLOCKWISE)
        text = " ".join(en.readtext(strip, detail=0, allowlist="0123456789 "))
        numbers = re.findall(r"\d{8,13}", text)
        if numbers:
            return max(numbers, key=len)
    return ""


def fix_year(text):
    """Normalise a Persian-calendar year to 13xx/14xx. OCR often drops the leading 1 or
    turns it into '|'."""
    d = re.sub(r"\D", "", re.sub(r"[|Il!ا]", "1", text.translate(FA2EN)))
    m = re.search(r"1[34]\d\d", d)
    if m:
        return m.group(0)
    if len(d) == 3 and d[0] in "34":
        return "1" + d
    if len(d) == 2:
        return ("13" if int(d) >= 30 else "14") + d
    return d


def read_year(img, box):
    """Try several reads (wider left margin, with and without allowlist) and return the
    first that looks like a valid year."""
    fa, _ = get_readers()
    best = ""
    for pad_left in (18, 4):
        for allow in (DIGITS, None):
            y = fix_year(read_box(img, box, fa, allow, pad_left=pad_left))
            if re.fullmatch(r"1[34]\d\d", y):
                return y
            best = best or y
    return best


def read_alnum(img, box, min_len):
    """Read a Latin code. If the first read is too short, retry with a wider crop and then
    with the Persian reader's Latin charset."""
    fa, en = get_readers()
    best = ""
    for reader, pad in ((en, 4), (en, 10), (fa, 4)):
        t = re.sub(r"[^A-Z0-9]", "", read_box(img, box, reader, ALNUM, pad=pad).upper())
        if len(t) >= min_len:
            return t
        if len(t) > len(best):
            best = t
    return best


def read_vote(img, box, min_len):
    """Read a short Latin code several ways (different crops, upscaling, both readers) and
    pick the candidate with the highest summed confidence. A single read can flip one
    character (e.g. "111SE" -> "M11SE"); independent reads rarely agree on the same mistake."""
    fa, en = get_readers()
    h, w = img.shape[:2]
    x0, x1, y0, y1 = box
    scores = {}
    for reader, scale, pad_left in ((en, 1, 4), (en, 1, 16), (en, 2, 10), (en, 3, 10), (fa, 1, 10)):
        crop = img[max(0, y0 - 4): min(h, y1 + 4), max(0, x0 - pad_left): min(w, x1 + 4)]
        if scale != 1:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        ch, cw = crop.shape[:2]
        res = reader.recognize(crop, horizontal_list=[[0, cw, 0, ch]], free_list=[], detail=1, allowlist=ALNUM)
        if not res:
            continue
        text = re.sub(r"[^A-Z0-9]", "", "".join(r[1] for r in res).upper())
        conf = float(np.mean([r[2] for r in res]))
        if len(text) >= min_len:
            scores[text] = scores.get(text, 0.0) + conf
    if scores:
        return max(scores, key=lambda t: (scores[t], len(t)))
    return read_alnum(img, box, min_len)


def read_back_value(img, box, key):
    """Read one back-side value with the recogniser suited to its field."""
    fa, _ = get_readers()
    if key == "model_type":
        return read_vote(img, box, MIN_LEN[key])
    if key in MIN_LEN:
        return read_alnum(img, box, MIN_LEN[key])
    if key == "year":
        return read_year(img, box)
    text = clean_fa(read_box(img, box, fa))
    if key == "fuel":
        return snap(text, FUELS)
    if key == "make":
        return snap(text, MAKES)
    return text


def label_column(img, rows, w):
    """Right edge shared by the back's labels (they are right-aligned). Taken from rows whose
    label is recognised; otherwise from the most common right edge."""
    fa, _ = get_readers()
    anchors = []
    for row in rows:
        for b in row[:3]:
            if b[1] - b[0] > 0.25 * w:
                continue
            if difflib.get_close_matches(norm(read_box(img, b, fa)), BACK_WORDS, n=1, cutoff=0.6):
                anchors.append(b)
                break
    if anchors:
        return float(np.median([b[1] for b in anchors]))
    xs = [b[1] for r in rows for b in r]
    if not xs:
        return None
    bins = {}
    for x in xs:
        bins.setdefault(int(x / (0.03 * w)), []).append(x)
    return float(np.median(max(bins.values(), key=len)))


def back_entries(rows, L1, tol, w):
    """Rows of the back card as (row_index, label_box_or_None), top to bottom.
    The small bold labels are sometimes not detected at all; such a row is kept if it lies
    between two labelled rows and holds a real value box."""
    labelled = {}
    for i, row in enumerate(rows):
        cands = [b for b in row if abs(b[1] - L1) <= tol]
        if cands:
            labelled[i] = min(cands, key=lambda b: abs(b[1] - L1))
    if not labelled:
        return []
    lh = float(np.median([b[3] - b[2] for b in labelled.values()]))
    entries = []
    for i in range(min(labelled), max(labelled) + 1):
        if i in labelled:
            entries.append((i, labelled[i]))
        elif any(b[1] <= L1 + tol and (b[1] - b[0]) > 0.05 * w and (b[3] - b[2]) >= 0.5 * lh
                 for b in rows[i]):
            entries.append((i, None))
    if len(entries) != len(BACK_ORDER):  # stray marks may add false rows: prefer labelled ones
        only = [e for e in entries if e[1] is not None]
        if len(only) == len(BACK_ORDER):
            entries = only
    return entries


def assign_keys(img, entries, w):
    """Map entry index -> field key. With exactly 10 rows the fixed order is used. Otherwise
    labels are fuzzy-matched and the gaps are filled using the fixed order."""
    fa, _ = get_readers()
    if len(entries) == len(BACK_ORDER):
        return dict(enumerate(BACK_ORDER))
    keys = {}
    for k, (_, lb) in enumerate(entries):
        if lb is not None and lb[1] - lb[0] <= 0.11 * w:
            m = difflib.get_close_matches(norm(read_box(img, lb, fa)), BACK_WORDS, n=1, cutoff=0.6)
            if m:
                keys[k] = BACK_WORDS[m[0]]
    for order in (list(range(len(entries))), list(reversed(range(len(entries))))):
        for k in order:
            if k in keys:
                continue
            used = set(keys.values())
            for j in sorted(keys, key=lambda j: abs(j - k)):  # nearest known row decides
                idx = BACK_ORDER.index(keys[j]) + (k - j)
                if 0 <= idx < len(BACK_ORDER) and BACK_ORDER[idx] not in used:
                    keys[k] = BACK_ORDER[idx]
                break
    return keys


def parse_back(img, dbg):
    """Parse the back of the card. Rows are keyed by the fixed field order; the value of a
    row is the region left of the label column (also when label and value share one box)."""
    w = img.shape[1]
    boxes = [b for b in detect_boxes(img) if (b[3] - b[2]) <= 1.5 * (b[1] - b[0])]  # drop vertical text
    rows = group_rows(boxes)
    L1 = label_column(img, rows, w)
    data = {}

    if L1 is not None:
        tol = 0.04 * w
        entries = back_entries(rows, L1, tol, w)
        keys = assign_keys(img, entries, w)
        heights = [lb[3] - lb[2] for _, lb in entries if lb is not None]
        lh = float(np.median(heights)) if heights else 0
        dbg.append({"back_label_col_right": round(L1), "rows": len(entries)})

        for k, (i, lb) in enumerate(entries):
            key = keys.get(k)
            if not key:
                continue
            # label and value detected as one box
            merged = lb is not None and (lb[1] - lb[0]) > (LABEL_W[key] + 0.025) * w
            vals = [b for b in rows[i]
                    if b[1] <= L1 + tol and (b[3] - b[2]) >= 0.5 * lh
                    and not (b is lb and not merged)]
            vals = chain_from_right(vals, 0.1 * w) if vals else []
            if not vals:
                dbg.append({"back_row": i, "label": key, "value": None})
                continue
            cut = int(L1 - (LABEL_W[key] + 0.006) * w)  # left edge of the label
            vx0 = min(b[0] for b in vals)
            vx1 = max(cut if b is lb else b[1] for b in vals)
            y0, y1 = min(b[2] for b in vals), max(b[3] for b in vals)
            if vx1 - vx0 < 15:
                continue
            data[key] = read_back_value(img, (vx0, vx1, y0, y1), key)
            dbg.append({"back_row": i, "label": key, "merged": merged,
                        "label_found": lb is not None, "value": data[key]})

    data["serial_no"] = read_serial(img)
    return data


# --------------------------------------------------------------------------- front side
def persian_only(text):
    """Keep Persian letters only (drops OCR noise such as ';' and '=')."""
    return re.sub(r"\s+", " ", re.sub(r"[^آ-ی\u200c ]", " ", text)).strip()


def drop_label_tokens(text, words):
    """Remove label words from the start of a line and return the rest (the value)."""
    toks = [t for t in re.split(r"[\s/():：]+", text) if t]
    ref = [norm(x) for x in words]
    drops = 0
    while toks and drops < len(words) + 1 and difflib.get_close_matches(norm(toks[0]), ref, n=1, cutoff=0.6):
        toks.pop(0)
        drops += 1
    return " ".join(toks)


def owner_value(text):
    """Value of "مشخصات مالک (حقیقی/حقوقی): <name>". The small "(حقیقی/حقوقی)" text always has
    one '/', so even when OCR garbles its words, everything up to one word after the '/'
    is dropped."""
    toks = text.split()
    for i, t in enumerate(toks[:7]):
        if "/" in t:
            cut = i + 2 if (t.strip("()") == "/" or t.endswith("/")) else i + 1
            return " ".join(toks[cut:])
    # No '/': drop label words fuzzily. "(حقیقی/حقوقی)" is two words; if only one was
    # recognised, the next token is its garbled twin and must go too.
    toks = [t for t in re.split(r"[\s/():：]+", text) if t]
    ref = [norm(x) for x in OWNER_WORDS]
    seen, drops = set(), 0
    while toks and drops < 5:
        m = difflib.get_close_matches(norm(toks[0]), ref, n=1, cutoff=0.6)
        if not m:
            break
        seen.add(m[0])
        toks.pop(0)
        drops += 1
    if len(seen & {norm("حقیقی"), norm("حقوقی")}) == 1 and len(toks) > 2 and not toks[0].startswith("سید"):
        toks.pop(0)
    return " ".join(toks)


def front_kind(line):
    """Classify a front-side text line: vin / plate / owner / father / national / None."""
    n = norm(line)
    if "scanner" in n.lower():  # CamScanner watermark
        return None
    if "VIN" in n.upper() or (re.search(r"[A-Za-z]", n) and not re.search(r"[آ-ی]", n)
                              and len(re.sub(r"[^A-Za-z0-9]", "", n)) >= 12):
        return "vin"
    for kind in ("plate", "owner", "father", "national"):
        if kind == "national" and "کارت" in n:  # the card title also contains "شناسایی"
            continue
        if any(k in n for k in FRONT_KW[kind]):
            return kind
    return None


def find_national_id(lines):
    """Find the national ID in any recognised string, independent of its label: a run of
    10 digits (or 9 with the leading zero lost) that passes the checksum."""
    fallback = ""
    for line in lines:
        t = line.translate(FA2EN).replace("|", "1")  # OCR often reads the digit 1 as '|'
        for m in re.finditer(r"\d(?:[\s\-]?\d){8,9}", t):
            d = re.sub(r"\D", "", m.group(0))
            cand = d if len(d) == 10 else d.zfill(10) if len(d) == 9 else ""
            if cand and national_id_ok(cand):
                return cand
            if len(d) == 10 and not fallback:
                fallback = d
    return fallback


def read_national(img, row, line):
    """National ID from a row: digits in the recognised line, else re-read the digit part
    (left side of the merged line) with a digit allowlist."""
    d = re.sub(r"\D", "", line.translate(FA2EN).replace("|", "1"))
    if len(d) == 10:
        return d
    fa, _ = get_readers()
    for b in sorted(row, key=lambda b: b[0]):  # left-most box first
        for frac in (1.0, 0.45):
            box = (b[0], b[0] + int((b[1] - b[0]) * frac), b[2], b[3])
            t = re.sub(r"\D", "", read_box(img, box, fa, DIGITS).translate(FA2EN))
            if len(t) == 10:
                return t
    return d


def parse_plate(crop, dbg=None):
    """Plate: read the large boxes left to right and build it from tokens
    (2 digits, letter, 3 digits, city code)."""
    fa, _ = get_readers()
    boxes = detect_boxes(crop)
    if not boxes:
        return ""
    maxh = max(b[3] - b[2] for b in boxes)
    boxes = sorted([b for b in boxes if (b[3] - b[2]) >= 0.45 * maxh], key=lambda b: b[0])
    items = [read_box(crop, b, fa, DIGITS + PLATE_LETTERS).translate(FA2EN).replace(" ", "") for b in boxes]
    if dbg is not None:
        dbg.append({"plate_items": items})
    tokens = [t for item in items for t in re.findall(r"\d+|[آ-ی]+", item)]
    letters = [t for t in tokens if not t.isdigit()]
    three = [t for t in tokens if t.isdigit() and len(t) == 3]
    two = [t for t in tokens if t.isdigit() and len(t) == 2]
    if letters and three and two:
        tail = f" - ایران {two[-1]}" if len(two) > 1 else ""
        return f"{two[0]} {letters[0]} {three[0]}{tail}"
    return ""


def parse_front(img, dbg):
    """Parse the front: owner, national ID, father's name, VIN and plate."""
    fa, en = get_readers()
    h, w = img.shape[:2]
    infos = []
    for i, row in enumerate(group_rows(detect_boxes(img))):
        maxh = max(b[3] - b[2] for b in row)
        kept = [b for b in row if (b[3] - b[2]) >= 0.7 * maxh]  # drops the small-font "(حقیقی/حقوقی)"
        line = " ".join(read_box(img, b, fa) for b in kept)  # right to left
        infos.append({"row": row, "line": line, "kind": front_kind(line)})
        dbg.append({"front_row": i, "kind": infos[-1]["kind"], "text": line})

    # Right-aligned rows whose keyword was not recognised get their kind from the fixed order.
    right = [x for x in infos if x["kind"] != "vin" and x["row"][0][1] >= 0.8 * w
             and x["row"][0][1] - x["row"][0][0] > 0.1 * w]
    found = {x["kind"] for x in infos if x["kind"]}
    for k, x in enumerate(right):
        if x["kind"] is None and k < len(FRONT_ORDER) and FRONT_ORDER[k] not in found:
            x["kind"] = FRONT_ORDER[k]
            found.add(x["kind"])

    data, plate_y = {}, None
    for x in infos:
        kind, row, line = x["kind"], x["row"], x["line"]
        if kind == "plate":
            plate_y = max(b[3] for b in row)  # the plate itself sits below its label
        elif kind == "vin" and "vin" not in data:
            t = re.sub(r"[^A-Z0-9]", "", read_box(img, union(row), en, ALNUM + ":").upper())
            t = re.sub(r"^VIN", "", t)[-15:]
            data["vin"] = t.replace("O", "0").replace("I", "1").replace("Q", "0")  # not valid in a VIN
        elif kind == "national" and "national_id" not in data:
            data["national_id"] = read_national(img, row, line)
        elif kind == "father" and "father" not in data:
            data["father"] = persian_only(drop_label_tokens(clean_fa(line), FATHER_WORDS))
        elif kind == "owner" and "owner" not in data:
            raw = owner_value(clean_fa(line))
            data["owner"] = persian_only(raw)
            if re.search(r"[;=,|]", raw):  # garbled small text: re-read the name region only
                name_box = (min(b[0] for b in row), int(max(b[1] for b in row) - 0.31 * w),
                            min(b[2] for b in row), max(b[3] for b in row))
                if name_box[1] - name_box[0] > 40:
                    alt_raw = clean_fa(read_box(img, name_box, fa))
                    alt = persian_only(alt_raw)
                    dbg.append({"owner_first_read": data["owner"], "owner_name_crop": alt_raw})
                    if len(alt.split()) >= 2 and not re.search(r"[;=,|/]", alt_raw):
                        data["owner"] = alt

    # If the national ID is missing or fails the checksum, search every line for a valid one.
    if not national_id_ok(data.get("national_id", "")):
        cand = find_national_id([x["line"] for x in infos])
        if cand:
            data["national_id"] = cand

    y0 = plate_y if plate_y else int(h * 0.70)
    crop = img[y0: min(h, y0 + int(h * 0.26)), int(w * 0.28):]
    data["plate"] = parse_plate(crop, dbg)
    if not data["plate"]:  # fallback: pattern "3 digits, letter, 2 digits" in any line
        for x in infos:
            m = re.search(r"(\d{3})\s*([آ-ی])\s*(\d{2})(?!\d)", x["line"].translate(FA2EN))
            if m:
                data["plate"] = f"{m.group(3)} {m.group(2)} {m.group(1)}"
                break
    return data


# --------------------------------------------------------------------------- entry point
def extract_card(blobs, debug=False):
    """Extract card fields from a list of image byte strings.

    Each image may hold the front, the back, or both (stacked or side by side). Results from
    all images are merged into one dict keyed as in COLUMNS. With debug=True the dict also
    contains a "_debug" list showing what was read in every row.
    """
    result, warnings, dbg = {}, [], []
    for n, blob in enumerate(blobs, 1):
        try:
            img = decode(blob)
        except ValueError as e:
            warnings.append(f"عکس {n}: {e}")
            continue
        parts = split_sides(img)
        margins = [side_margin(q) for q in parts]
        if len(parts) == 2:  # the back is the half with the higher score (tie: second half)
            sides = ["front", "front"]
            sides[0 if margins[0] > margins[1] else 1] = "back"
        else:
            sides = ["back" if margins[0] > 0 else "front"]
        for sub, side, mg in zip(parts, sides, margins):
            dbg.append({"image": n, "side": side, "margin": mg, "size": list(sub.shape[:2])})
            part = parse_back(sub, dbg) if side == "back" else parse_front(sub, dbg)
            for k, v in part.items():
                if v and not result.get(k):
                    result[k] = v

    if result.get("national_id") and not national_id_ok(result["national_id"]):
        warnings.append("کد ملی چک‌سام معتبر ندارد")
    if result.get("vin") and len(result["vin"]) != 15:
        warnings.append(f"طول VIN برابر {len(result['vin'])} است (باید ۱۵ باشد)")
    result["warnings"] = "؛ ".join(warnings)
    if debug:
        result["_debug"] = dbg
    return result
