"""FastAPI backend + SQLite storage."""
import csv
import glob
import io
import json
import os
import re
import sqlite3
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel

from . import compliance_engine as engine
from . import ml_pipeline
from . import sample_data
from .ml_pipeline import ShelfPipeline

APP_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOADS, OUTPUTS, STATIC = (os.path.join(APP_DIR, n) for n in ("uploads", "outputs", "static"))
REFS = ml_pipeline.REFS_DIR
DB_PATH = os.environ.get("SHELF_DB", os.path.join(APP_DIR, "shelf.db"))
SAMPLE = os.path.join(APP_DIR, "sample_shelf.jpg")
MAX_UPLOAD = 15 * 1024 * 1024
IST = timezone(timedelta(hours=5, minutes=30))
SKU_RE = re.compile(r"^[A-Za-z0-9-]+$")
SLOT_RE = re.compile(r"^[A-H][1-9]\d?$")
SHELF_RE = re.compile(r"^[A-Za-z0-9_-]+$")
REF_EXTS = (".jpg", ".jpeg", ".png", ".webp")

pipeline = ShelfPipeline()
# Paddle predictors are not thread-safe: run all inference on one dedicated thread.
inference = ThreadPoolExecutor(max_workers=1)

SCHEMA = """
CREATE TABLE IF NOT EXISTS products(sku TEXT PRIMARY KEY, name TEXT, price REAL, expected_qty INTEGER);
CREATE TABLE IF NOT EXISTS planograms(shelf_id TEXT, slot TEXT, sku TEXT REFERENCES products(sku), PRIMARY KEY(shelf_id, slot));
CREATE TABLE IF NOT EXISTS inspections(id INTEGER PRIMARY KEY AUTOINCREMENT, shelf_id TEXT, created_at TEXT,
  original TEXT, annotated TEXT, metrics TEXT, meta TEXT, planogram TEXT, inventory TEXT);
CREATE TABLE IF NOT EXISTS detections(id INTEGER PRIMARY KEY, inspection_id INTEGER, slot TEXT, class TEXT, sku TEXT,
  label TEXT, status TEXT, det_conf REAL, similarity REAL, x1 REAL, y1 REAL, x2 REAL, y2 REAL);
CREATE TABLE IF NOT EXISTS price_checks(id INTEGER PRIMARY KEY, inspection_id INTEGER, slot TEXT, product TEXT,
  catalog_price REAL, detected_price REAL, ocr_text TEXT, corrected INTEGER, status TEXT);
CREATE TABLE IF NOT EXISTS issues(id INTEGER PRIMARY KEY, inspection_id INTEGER, type TEXT, severity TEXT, slot TEXT, message TEXT);
CREATE TABLE IF NOT EXISTS recommendations(id INTEGER PRIMARY KEY, inspection_id INTEGER, sku TEXT, product TEXT,
  slot TEXT, quantity INTEGER, priority TEXT);
"""


@contextmanager
def db():
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.row_factory = sqlite3.Row
    try:
        with con:
            yield con
    finally:
        con.close()


def init():
    for folder in (UPLOADS, OUTPUTS, STATIC, REFS):
        os.makedirs(folder, exist_ok=True)
    if not os.path.exists(SAMPLE):
        sample_data.make_sample_shelf(SAMPLE)
    with db() as con:
        con.executescript(SCHEMA)
        if con.execute("SELECT COUNT(*) FROM products").fetchone()[0] == 0:
            sample_data.make_references(REFS)
            for sku, row in sample_data.CATALOG.items():
                con.execute("INSERT OR IGNORE INTO products VALUES(?,?,?,?)", (sku, row[0], row[1], row[2]))
            for slot, sku in sample_data.PLANOGRAM.items():
                con.execute("INSERT OR IGNORE INTO planograms VALUES(?,?,?)", (sample_data.SHELF_ID, slot, sku))


def _ref_files(sku):
    files = sorted(glob.glob(os.path.join(REFS, f"{sku}_*.*")))
    return [os.path.basename(f) for f in files if f.lower().endswith(REF_EXTS)]


def _next_sku(con):
    nums = [0]
    for (s,) in con.execute("SELECT sku FROM products"):
        m = re.match(r"^P(\d+)$", s)
        if m:
            nums.append(int(m.group(1)))
    return f"P{max(nums) + 1:03d}"


def _read_upload(upload: UploadFile):
    data = upload.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Image larger than 15 MB")
    try:
        return ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:
        raise HTTPException(400, "Not a readable image file")


def _save_ref_image(sku: str, image: Image.Image):
    img = image.convert("RGB").copy()
    img.thumbnail((1024, 1024))
    fname = f"{sku}_{uuid.uuid4().hex[:8]}.jpg"
    img.save(os.path.join(REFS, fname), quality=92)
    return fname


def _product_payload(con, sku: str):
    row = con.execute("SELECT * FROM products WHERE sku=?", (sku,)).fetchone()
    if not row:
        raise HTTPException(404, f"Product '{sku}' not found")
    slots = [{"shelf_id": r["shelf_id"], "slot": r["slot"]}
             for r in con.execute("SELECT shelf_id, slot FROM planograms WHERE sku=? ORDER BY shelf_id, slot", (sku,))]
    refs = [{"filename": f, "url": f"/files/refs/{f}"} for f in _ref_files(sku)]
    return {**dict(row), "refs": refs, "slots": slots}


class ProductUpdate(BaseModel):
    name: str
    price: float
    expected_qty: int = 2


class PlanogramUpdate(BaseModel):
    slots: dict[str, str]


def catalog(shelf_id):
    with db() as con:
        products = {r["sku"]: dict(r) for r in con.execute("SELECT * FROM products")}
        plan = {r["slot"]: r["sku"] for r in
                con.execute("SELECT slot, sku FROM planograms WHERE shelf_id=?", (shelf_id,))}
    if not plan:
        raise HTTPException(404, f"No planogram for shelf '{shelf_id}'")
    return products, plan


def _warmup():
    """Preload and warm up all three models on the single inference thread at startup."""
    try:
        tiny = Image.new("RGB", (64, 64), (240, 240, 240))
        pipeline.detector.detect(tiny)
        pipeline.recognizer._load_refs()
        pipeline.ocr.read(tiny)
    except Exception:
        pass


@asynccontextmanager
async def lifespan(_app):
    if os.environ.get("SHELF_PRELOAD", "1") == "1":
        inference.submit(_warmup)
    yield


init()
app = FastAPI(title="AI Retail Shelf Intelligence", lifespan=lifespan)
app.mount("/files/uploads", StaticFiles(directory=UPLOADS), name="uploads")
app.mount("/files/outputs", StaticFiles(directory=OUTPUTS), name="outputs")
app.mount("/files/refs", StaticFiles(directory=REFS), name="refs")


@app.get("/")
def home():
    return FileResponse(os.path.join(STATIC, "index.html"))


@app.get("/api/health")
def health():
    return {"ok": True, "loaded": sorted(pipeline._models), "errors": pipeline.errors}


@app.get("/api/catalog")
def get_catalog():
    with db() as con:
        skus = [r["sku"] for r in con.execute("SELECT sku FROM products ORDER BY sku")]
        products = [_product_payload(con, s) for s in skus]
        shelves = {}
        for r in con.execute("SELECT shelf_id, slot, sku FROM planograms ORDER BY shelf_id, slot"):
            shelves.setdefault(r["shelf_id"], {})[r["slot"]] = r["sku"]
    return {"products": products, "shelves": shelves,
            "default_shelf_id": sample_data.SHELF_ID, "sim_threshold": ml_pipeline.SIM_THRESHOLD}


@app.post("/api/catalog/products")
def register_product(
    name: str = Form(...),
    price: float = Form(...),
    expected_qty: int = Form(2),
    sku: Optional[str] = Form(None),
    shelf_id: Optional[str] = Form(None),
    slot: Optional[str] = Form(None),
    files: list[UploadFile] = File(default=[]),
    inspection_id: Optional[int] = Form(None),
    detection_id: Optional[int] = Form(None),
):
    clean_name = name.strip()
    if not clean_name:
        raise HTTPException(400, "Product name is required")
    if price < 0 or expected_qty < 1:
        raise HTTPException(400, "Price must be >= 0 and expected quantity >= 1")

    uploads = [f for f in files if f.filename]
    images = [_read_upload(f) for f in uploads]

    clean_slot = slot.strip().upper() if slot and slot.strip() else None
    clean_shelf = (shelf_id.strip() if shelf_id and shelf_id.strip() else sample_data.SHELF_ID)
    if clean_slot and not SLOT_RE.match(clean_slot):
        raise HTTPException(400, "Slot must look like A1, B2, C3 (row A-H, column 1-99)")
    if clean_slot and not SHELF_RE.match(clean_shelf):
        raise HTTPException(400, "Shelf ID may only contain letters, numbers, '-' or '_'")

    with db() as con:
        if sku and sku.strip():
            clean_sku = sku.strip()
            if not SKU_RE.match(clean_sku):
                raise HTTPException(400, "SKU may only contain letters, numbers, and '-' (no underscores or spaces)")
            if con.execute("SELECT 1 FROM products WHERE sku=?", (clean_sku,)).fetchone():
                raise HTTPException(409, f"SKU '{clean_sku}' already exists")
        else:
            clean_sku = _next_sku(con)

        if inspection_id is not None and detection_id is not None:
            insp = con.execute("SELECT original FROM inspections WHERE id=?", (inspection_id,)).fetchone()
            det = con.execute("SELECT x1,y1,x2,y2 FROM detections WHERE id=? AND inspection_id=?",
                              (detection_id, inspection_id)).fetchone()
            if not insp or not det:
                raise HTTPException(404, "Inspection or detection not found")
            src_path = os.path.join(UPLOADS, insp["original"])
            if not os.path.exists(src_path):
                raise HTTPException(404, "Original inspection image not found on disk")
            with Image.open(src_path) as src_img:
                x1, y1, x2, y2 = (max(0, int(det["x1"])), max(0, int(det["y1"])),
                                  min(src_img.width, int(det["x2"])), min(src_img.height, int(det["y2"])))
                if x2 <= x1 or y2 <= y1:
                    raise HTTPException(400, "Invalid detection bounding box")
                images.append(src_img.convert("RGB").crop((x1, y1, x2, y2)))

        if not images:
            raise HTTPException(400, "Upload at least one reference product image (or register from a detection)")

        for img in images:
            _save_ref_image(clean_sku, img)

        con.execute("INSERT INTO products(sku,name,price,expected_qty) VALUES(?,?,?,?)",
                    (clean_sku, clean_name, float(price), int(expected_qty)))
        if clean_slot:
            con.execute("INSERT OR REPLACE INTO planograms(shelf_id,slot,sku) VALUES(?,?,?)",
                        (clean_shelf, clean_slot, clean_sku))
        return _product_payload(con, clean_sku)


@app.put("/api/catalog/products/{sku}")
def update_product(sku: str, body: ProductUpdate):
    clean_name = body.name.strip()
    if not clean_name:
        raise HTTPException(400, "Product name is required")
    if body.price < 0 or body.expected_qty < 1:
        raise HTTPException(400, "Price must be >= 0 and expected quantity >= 1")
    with db() as con:
        cur = con.execute("UPDATE products SET name=?, price=?, expected_qty=? WHERE sku=?",
                          (clean_name, float(body.price), int(body.expected_qty), sku))
        if cur.rowcount == 0:
            raise HTTPException(404, f"Product '{sku}' not found")
        return _product_payload(con, sku)


@app.post("/api/catalog/products/{sku}/refs")
def add_product_refs(sku: str, files: list[UploadFile] = File(...)):
    uploads = [f for f in files if f.filename]
    if not uploads:
        raise HTTPException(400, "Choose at least one image file")
    with db() as con:
        if not con.execute("SELECT 1 FROM products WHERE sku=?", (sku,)).fetchone():
            raise HTTPException(404, f"Product '{sku}' not found")
        for f in uploads:
            _save_ref_image(sku, _read_upload(f))
        return _product_payload(con, sku)


@app.delete("/api/catalog/products/{sku}/refs/{filename}")
def delete_product_ref(sku: str, filename: str):
    if os.path.basename(filename) != filename or not filename.startswith(f"{sku}_"):
        raise HTTPException(400, "Invalid reference filename")
    path = os.path.join(REFS, filename)
    if not os.path.exists(path):
        raise HTTPException(404, "Reference image not found")
    os.remove(path)
    with db() as con:
        return _product_payload(con, sku)


@app.delete("/api/catalog/products/{sku}")
def delete_product(sku: str):
    with db() as con:
        if not con.execute("SELECT 1 FROM products WHERE sku=?", (sku,)).fetchone():
            raise HTTPException(404, f"Product '{sku}' not found")
        con.execute("DELETE FROM planograms WHERE sku=?", (sku,))
        con.execute("DELETE FROM products WHERE sku=?", (sku,))
    for fname in _ref_files(sku):
        os.remove(os.path.join(REFS, fname))
    return {"deleted": sku}


@app.put("/api/planogram/{shelf_id}")
def update_planogram(shelf_id: str, body: PlanogramUpdate):
    clean_shelf = shelf_id.strip()
    if not clean_shelf or not SHELF_RE.match(clean_shelf):
        raise HTTPException(400, "Shelf ID may only contain letters, numbers, '-' or '_'")
    if not body.slots:
        raise HTTPException(400, "Planogram must contain at least one slot")
    cleaned = {}
    for raw_slot, sku in body.slots.items():
        slot = raw_slot.strip().upper()
        if not SLOT_RE.match(slot):
            raise HTTPException(400, f"Invalid slot '{raw_slot}' (expected e.g. A1, B2)")
        cleaned[slot] = sku.strip()
    with db() as con:
        valid = {r[0] for r in con.execute("SELECT sku FROM products")}
        missing = sorted(set(cleaned.values()) - valid)
        if missing:
            raise HTTPException(400, f"Unknown SKU(s) in planogram: {', '.join(missing)}")
        con.execute("DELETE FROM planograms WHERE shelf_id=?", (clean_shelf,))
        for slot, sku in cleaned.items():
            con.execute("INSERT INTO planograms(shelf_id,slot,sku) VALUES(?,?,?)", (clean_shelf, slot, sku))
    return {"shelf_id": clean_shelf, "slots": cleaned}


@app.delete("/api/planogram/{shelf_id}")
def delete_planogram(shelf_id: str):
    with db() as con:
        shelves = [r[0] for r in con.execute("SELECT DISTINCT shelf_id FROM planograms")]
        if shelf_id not in shelves:
            raise HTTPException(404, f"Shelf '{shelf_id}' not found")
        if len(shelves) <= 1:
            raise HTTPException(400, "Cannot delete the last remaining shelf planogram")
        con.execute("DELETE FROM planograms WHERE shelf_id=?", (shelf_id,))
    return {"deleted": shelf_id}


@app.post("/api/inspect")
def inspect(file: Optional[UploadFile] = File(None), shelf_id: str = sample_data.SHELF_ID,
            sim_threshold: Optional[float] = None):
    if sim_threshold is not None and not (0.1 <= sim_threshold <= 0.99):
        raise HTTPException(400, "Similarity threshold must be between 0.1 and 0.99")
    products, plan = catalog(shelf_id)
    is_sample = file is None or not file.filename
    if is_sample:
        image = Image.open(SAMPLE).convert("RGB")
    else:
        image = _read_upload(file)
        image.thumbnail((2000, 2000))
    layout = None
    if is_sample:
        with open(os.path.splitext(SAMPLE)[0] + "_layout.json") as fh:
            layout = json.load(fh)
    ceiling = 3 * max((p["price"] for p in products.values()), default=50)
    try:
        detections, meta = inference.submit(pipeline.run, image, layout, ceiling, sim_threshold).result()
    except Exception as exc:
        raise HTTPException(500, f"Inference failed: {exc}")
    result = engine.evaluate(detections, products, plan, image.size)
    meta["input"] = "sample" if is_sample else "upload"

    stem = uuid.uuid4().hex
    original, annotated = f"{stem}.jpg", f"{stem}_annotated.jpg"
    image.save(os.path.join(UPLOADS, original), quality=92)
    engine.annotate(image, result["detections"], os.path.join(OUTPUTS, annotated))

    with db() as con:
        iid = con.execute(
            "INSERT INTO inspections(shelf_id,created_at,original,annotated,metrics,meta,planogram,inventory)"
            " VALUES(?,?,?,?,?,?,?,?)",
            (shelf_id, datetime.now(IST).isoformat(timespec="seconds"), original, annotated,
             json.dumps(result["metrics"]), json.dumps(meta),
             json.dumps(result["planogram"]), json.dumps(result["inventory"]))).lastrowid
        for d in result["detections"]:
            con.execute("INSERT INTO detections(inspection_id,slot,class,sku,label,status,det_conf,similarity,x1,y1,x2,y2)"
                        " VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                        (iid, d["slot"], d["class"], d.get("sku"), d["label"], d["status"],
                         d.get("det_conf"), d.get("similarity"), *d["box"]))
        for p in result["prices"]:
            con.execute("INSERT INTO price_checks(inspection_id,slot,product,catalog_price,detected_price,ocr_text,corrected,status)"
                        " VALUES(?,?,?,?,?,?,?,?)",
                        (iid, p["slot"], p["product"], p["catalog_price"], p["detected_price"],
                         p["ocr_text"], int(p["corrected"]), p["status"]))
        for i in result["issues"]:
            con.execute("INSERT INTO issues(inspection_id,type,severity,slot,message) VALUES(?,?,?,?,?)",
                        (iid, i["type"], i["severity"], i["slot"], i["message"]))
        for r in result["recommendations"]:
            con.execute("INSERT INTO recommendations(inspection_id,sku,product,slot,quantity,priority) VALUES(?,?,?,?,?,?)",
                        (iid, r["sku"], r["product"], r["slot"], r["quantity"], r["priority"]))
    return get_inspection(iid)


def load_row(con, iid):
    row = con.execute("SELECT * FROM inspections WHERE id=?", (iid,)).fetchone()
    if not row:
        raise HTTPException(404, "Inspection not found")
    return row


@app.get("/api/inspection/{iid}")
def get_inspection(iid: int):
    with db() as con:
        row = load_row(con, iid)
        def rows(table):
            return [dict(r) for r in con.execute(f"SELECT * FROM {table} WHERE inspection_id=? ORDER BY id", (iid,))]
        return {"id": iid, "shelf_id": row["shelf_id"], "created_at": row["created_at"],
                "original_url": f"/files/uploads/{row['original']}",
                "annotated_url": f"/files/outputs/{row['annotated']}",
                "metrics": json.loads(row["metrics"]), "meta": json.loads(row["meta"]),
                "planogram": json.loads(row["planogram"]), "inventory": json.loads(row["inventory"]),
                "detections": rows("detections"), "prices": rows("price_checks"),
                "issues": rows("issues"), "recommendations": rows("recommendations")}


def latest_id(shelf_id=None):
    with db() as con:
        sql, args = "SELECT MAX(id) FROM inspections", ()
        if shelf_id:
            sql, args = sql + " WHERE shelf_id=?", (shelf_id,)
        return con.execute(sql, args).fetchone()[0]


@app.get("/api/inventory")
def inventory():
    iid = latest_id()
    if iid is None:
        return {"inspection_id": None, "items": []}
    return {"inspection_id": iid, "items": get_inspection(iid)["inventory"]}


@app.get("/api/planogram/{shelf_id}")
def planogram(shelf_id: str):
    products, plan = catalog(shelf_id)
    iid = latest_id(shelf_id)
    data = get_inspection(iid) if iid else None
    return {"shelf_id": shelf_id, "inspection_id": iid,
            "expected": {s: products[k]["name"] for s, k in sorted(plan.items())},
            "slots": data["planogram"] if data else [],
            "compliance": data["metrics"]["planogram_compliance"] if data else None}


@app.get("/api/pricing/{iid}")
def pricing(iid: int):
    data = get_inspection(iid)
    return {"inspection_id": iid, "price_accuracy": data["metrics"]["price_accuracy"], "checks": data["prices"]}


@app.get("/api/analytics")
def analytics():
    with db() as con:
        history = [{"id": r["id"], "shelf_id": r["shelf_id"], "created_at": r["created_at"],
                    "input": json.loads(r["meta"])["input"], **json.loads(r["metrics"])}
                   for r in con.execute("SELECT * FROM inspections ORDER BY id")]
        newest = "(SELECT MAX(id) FROM inspections GROUP BY shelf_id)"
        issues = [dict(r) for r in con.execute(
            f"SELECT * FROM issues WHERE inspection_id IN {newest} ORDER BY "
            "CASE severity WHEN 'high' THEN 0 WHEN 'medium' THEN 1 ELSE 2 END, id")]
    latest = {h["shelf_id"]: h for h in history}
    states = [s for h in latest.values() for s in h["row_health"].values()]
    kpis = {"total_shelves": len(states), "healthy": states.count("Healthy"),
            "low_stock": states.count("Low Stock"), "stock_out": states.count("Stock Out")}
    return {"kpis": kpis, "history": history, "recent_issues": issues}


def safe_cell(value):
    """Stop spreadsheet apps treating OCR text as a formula."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@"):
        return "'" + value
    return value


@app.get("/api/reports/{iid}")
def report(iid: int):
    data = get_inspection(iid)
    out = io.StringIO()
    w = csv.writer(out)
    def row(*cells):
        w.writerow([safe_cell(c) for c in cells])
    row("Shelf audit report", iid)
    row("Shelf", data["shelf_id"]); row("Time (IST)", data["created_at"])
    row("Input", data["meta"]["input"]); row("Detection source", data["meta"]["detection_source"])
    row()
    row("Metric", "Value")
    for key, value in data["metrics"].items():
        if key != "row_health":
            row(key, "n/a" if value is None else value)
    for title, key, cols in (
            ("INVENTORY", "inventory", ["sku", "product", "slot", "expected", "detected", "availability", "status", "restock"]),
            ("PLANOGRAM", "planogram", ["slot", "expected", "actual", "facings", "state"]),
            ("PRICES", "prices", ["slot", "product", "catalog_price", "detected_price", "ocr_text", "corrected", "status"]),
            ("ISSUES", "issues", ["type", "severity", "slot", "message"])):
        row(); row(title); row(*cols)
        for item in data[key]:
            row(*[item[c] for c in cols])
    return Response("﻿" + out.getvalue(), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="shelf_audit_{iid}.csv"'})
