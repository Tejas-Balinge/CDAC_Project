"""Catalog, planogram, placeholder reference images and the synthetic test shelf."""
import json
import os

from PIL import Image, ImageDraw

from .compliance_engine import load_font

APP_DIR = os.path.dirname(os.path.abspath(__file__))
SHELF_ID = "S1"
# sku: (name, price in INR, expected facings, pack colour, text colour)
CATALOG = {
    "P001": ("Coca-Cola", 40, 2, "#d3121f", "white"),
    "P002": ("Pepsi", 40, 2, "#0a4ea3", "white"),
    "P003": ("Sprite", 40, 2, "#0f9d58", "white"),
    "P004": ("Fanta", 40, 2, "#f57c00", "white"),
    "P005": ("Lays", 20, 2, "#f9d71c", "#7a1010"),
    "P006": ("Kurkure", 20, 2, "#7b1fa2", "#ffe14d"),
}
PLANOGRAM = {"A1": "P001", "A2": "P002", "A3": "P003", "A4": "P004", "B1": "P005", "B2": "P006"}


def draw_pack(draw, box, sku):
    name, _, _, colour, ink = CATALOG[sku]
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    draw.rounded_rectangle(box, radius=int(w * 0.12), fill=colour, outline="#222222", width=2)
    draw.rectangle([x1 + w * .08, y1 + h * .36, x2 - w * .08, y1 + h * .62], fill="white")
    draw.rectangle([x1 + w * .1, y1 + h * .38, x2 - w * .1, y1 + h * .60], fill=colour)
    size = int(w * 0.24)
    font = load_font(size)
    while draw.textlength(name, font=font) > w * 0.78 and size > 8:
        size -= 1
        font = load_font(size)
    draw.text(((x1 + x2) / 2, y1 + h * .49), name, fill=ink, font=font, anchor="mm")
    draw.ellipse([x1 + w * .35, y1 + h * .08, x2 - w * .35, y1 + h * .08 + w * .3], fill=ink)


def make_references(refs_dir=os.path.join(APP_DIR, "catalog_refs"), overwrite=False):
    os.makedirs(refs_dir, exist_ok=True)
    for sku, row in CATALOG.items():
        path = os.path.join(refs_dir, f"{sku}_{row[0]}.jpg")
        if overwrite or not os.path.exists(path):
            img = Image.new("RGB", (170, 280), "#eeeae3")
            draw_pack(ImageDraw.Draw(img), [10, 10, 160, 270], sku)
            img.save(path, quality=95)


def make_sample_shelf(path=os.path.join(APP_DIR, "sample_shelf.jpg")):
    """Planted faults: Pepsi tag Rs 45, Fanta/Sprite swapped, one Sprite facing and all Kurkure missing."""
    W, H = 1600, 900
    img = Image.new("RGB", (W, H), "#eeeae3")
    d = ImageDraw.Draw(img)
    layout = []
    for top in (390, 810):
        d.rectangle([0, top, W, top + 80], fill="#8b6b4a")

    def place(sku, cx, y):
        box = [cx - 75, y, cx + 75, y + 260]
        if sku:
            draw_pack(d, box, sku)
        else:
            d.rectangle(box, fill="#cfc9bf")
        layout.append({"box": box, "class": "product" if sku else "empty_space"})

    # row A: four slots of 400 px, two facings each
    for slot, skus in enumerate((["P001", "P001"], ["P002", "P002"], ["P004", "P004"], ["P003", None])):
        for k, sku in enumerate(skus):
            place(sku, 110 + slot * 400 + k * 180, 125)
    # row B: two slots of 800 px
    for slot, skus in enumerate((["P005", "P005"], [None, None])):
        for k, sku in enumerate(skus):
            place(sku, 300 + slot * 800 + k * 200, 545)

    font = load_font(40)
    tags = [(200, 405, 40), (600, 405, 45), (1000, 405, 40), (1400, 405, 40), (400, 825, 20), (1200, 825, 20)]
    for cx, y, price in tags:
        d.rectangle([cx - 80, y, cx + 80, y + 55], fill="white", outline="#111111", width=2)
        d.text((cx, y + 27), f"₹{price}", fill="#111111", font=font, anchor="mm")
    d.text((20, 20), "SYNTHETIC TEST SHELF  S1", fill="#555555", font=load_font(24))
    img.save(path, quality=95)
    with open(os.path.splitext(path)[0] + "_layout.json", "w") as fh:
        json.dump(layout, fh)
    return path
