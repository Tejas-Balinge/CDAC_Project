"""Slot assignment, planogram / price / inventory checks and image annotation."""
from statistics import median

from PIL import ImageDraw, ImageFont

ROW_NAMES = "ABCDEFGH"
COLORS = {"correct": "#16a34a", "empty": "#dc2626", "price_mismatch": "#dc2626",
          "misplaced": "#f59e0b", "unknown": "#7c3aed"}


def cluster_rows(detections, max_rows):
    """Group boxes into shelf rows using gaps between vertical centres."""
    if not detections:
        return []
    items = sorted(detections, key=lambda d: ((d["box"][1] + d["box"][3]) / 2,
                                              (d["box"][0] + d["box"][2]) / 2))
    height = median(d["box"][3] - d["box"][1] for d in items)
    rows = [[items[0]]]
    for d in items[1:]:
        prev = rows[-1]
        mean_y = sum((p["box"][1] + p["box"][3]) / 2 for p in prev) / len(prev)
        if (d["box"][1] + d["box"][3]) / 2 - mean_y > 0.5 * height:
            rows.append([d])
        else:
            prev.append(d)
    # Merge the closest rows if there are more than the planogram has.
    while len(rows) > max_rows:
        centres = [sum((d["box"][1] + d["box"][3]) / 2 for d in r) / len(r) for r in rows]
        i = min(range(len(rows) - 1), key=lambda k: centres[k + 1] - centres[k])
        rows[i:i + 2] = [rows[i] + rows[i + 1]]
    return rows


def assign_slots(detections, planogram, image_size):
    """planogram: {'A1': 'P001', ...}. Slots are equal-width columns of each row;
    several boxes in one column are facings of the same slot."""
    width, height = image_size
    slots_per_row = {}
    for slot in planogram:
        slots_per_row[slot[0]] = max(slots_per_row.get(slot[0], 0), int(slot[1:]))
    names = sorted(slots_per_row)
    rows = cluster_rows(detections, len(names))
    for i, row in enumerate(rows):
        if len(rows) == len(names):
            name = names[i]
        else:   # a whole row is missing: place by vertical position
            cy = sum((d["box"][1] + d["box"][3]) / 2 for d in row) / len(row)
            name = names[min(int(cy / height * len(names)), len(names) - 1)]
        n = slots_per_row[name]
        row.sort(key=lambda d: (d["box"][0] + d["box"][2]) / 2)
        exact = len(row) == n
        for j, d in enumerate(row):
            col = j if exact else min(int((d["box"][0] + d["box"][2]) / 2 / width * n), n - 1)
            d["row"], d["slot"] = name, f"{name}{col + 1}"
    return detections


def stock_status(detected, expected):
    if detected <= 0:
        return "Stock Out"
    return "Low Stock" if detected < expected else "Available"


def pct(num, den):
    return round(100.0 * num / den, 1) if den else None


def evaluate(detections, products, planogram, image_size):
    """products: {sku: {'name','price','expected_qty'}}"""
    assign_slots(detections, planogram, image_size)
    name = lambda sku: products[sku]["name"] if sku in products else "Unknown / Review"
    items = [d for d in detections if d["class"] == "product"]
    for d in detections:
        if d["class"] == "empty_space":
            d.update(label="Empty space", status="empty", sku=None)
            continue
        d["label"] = name(d.get("sku"))
        if d.get("sku") not in products:
            d["status"] = "unknown"
        elif d["sku"] != planogram.get(d["slot"]):
            d["status"] = "misplaced"
        else:
            d["status"] = "correct"

    plan, prices, issues = [], [], []

    def issue(kind, severity, slot, message):
        issues.append({"type": kind, "severity": severity, "slot": slot, "message": message})

    for slot in sorted(planogram):
        want = planogram[slot]
        here = [d for d in items if d.get("slot") == slot]
        found = sorted({d["label"] for d in here})
        if not here:
            state = "Empty"
            issue("Empty Slot", "high", slot, f"{name(want)} missing from {slot}")
        elif any(d["status"] == "misplaced" for d in here):
            state = "Misplaced"
            wrong = sorted({d["label"] for d in here if d["status"] == "misplaced"})
            issue("Misplaced", "medium", slot, f"{', '.join(wrong)} in {slot}; expected {name(want)}")
        elif any(d["status"] == "unknown" for d in here):
            state = "Review"
            issue("Unrecognised", "low", slot, f"Unrecognised item in {slot}; check manually")
        else:
            state = "Compliant"
        plan.append({"slot": slot, "expected": name(want), "actual": ", ".join(found) or "Empty",
                     "facings": len(here), "state": state})

        # Price check: one result per distinct tag price per recognised product in the slot.
        seen = {}
        for d in here:
            if d.get("sku") in products and d.get("price_tag"):
                seen.setdefault((d["sku"], d["price_tag"]["price"]), d["price_tag"])
        skus_here = {d["sku"] for d in here if d.get("sku") in products}
        for (sku, price), tag in seen.items():
            ok = abs(price - products[sku]["price"]) < 0.01
            prices.append({"slot": slot, "product": name(sku), "catalog_price": products[sku]["price"],
                           "detected_price": price, "ocr_text": tag["text"],
                           "corrected": tag["corrected"], "status": "Match" if ok else "Mismatch"})
            if not ok:
                issue("Price Mismatch", "high", slot,
                      f"{name(sku)} tag shows ₹{price:g}, catalog ₹{products[sku]['price']:g}")
                for d in here:
                    if d.get("sku") == sku and d["status"] == "correct":
                        d["status"] = "price_mismatch"
        for sku in sorted(skus_here - {s for s, _ in seen}):
            prices.append({"slot": slot, "product": name(sku), "catalog_price": products[sku]["price"],
                           "detected_price": None, "ocr_text": "", "corrected": False,
                           "status": "Tag Not Read"})

    inventory = []
    shelf_skus = set(planogram.values())
    for sku in sorted(s for s in shelf_skus if s in products):
        p = products[sku]
        detected = sum(1 for d in items if d.get("sku") == sku)
        expected = p["expected_qty"]
        status = stock_status(detected, expected)
        restock = max(expected - detected, 0)
        home = sorted(s for s, k in planogram.items() if k == sku)
        inventory.append({"sku": sku, "product": p["name"], "slot": ", ".join(home),
                          "expected": expected, "detected": detected,
                          "availability": pct(min(detected, expected), expected),
                          "status": status, "restock": restock})
        if status != "Available":
            issue(status, "high" if status == "Stock Out" else "medium", ", ".join(home),
                  f"{p['name']}: {detected}/{expected} on shelf, restock {restock}")

    rows = {}
    for item in inventory:
        if not item["slot"]:
            continue
        row = item["slot"][:1]
        rank = {"Available": 0, "Low Stock": 1, "Stock Out": 2}
        if rank[item["status"]] >= rank.get(rows.get(row), -1):
            rows[row] = item["status"]
    rows = {r: ("Healthy" if s == "Available" else s) for r, s in rows.items()}

    capacity = sum(products[s]["expected_qty"] for s in set(planogram.values()))
    expected_total = sum(i["expected"] for i in inventory)
    checked = [p for p in prices if p["status"] != "Tag Not Read"]
    metrics = {
        "products_detected": len(items),
        "empty_spaces": len(detections) - len(items),
        "unknown_items": sum(1 for d in items if d["status"] == "unknown"),
        "occupancy": pct(min(len(items), capacity), capacity),
        "availability": pct(sum(min(i["detected"], i["expected"]) for i in inventory), expected_total),
        "planogram_compliance": pct(sum(p["state"] == "Compliant" for p in plan), len(plan)),
        # None (not 100) when no tag could be read.
        "price_accuracy": pct(sum(p["status"] == "Match" for p in checked), len(checked)),
        "tags_checked": len(checked),
        "tags_not_read": len(prices) - len(checked),
        "row_health": rows,
    }
    recommendations = [{"sku": i["sku"], "product": i["product"], "slot": i["slot"], "quantity": i["restock"],
                        "priority": "High" if i["status"] == "Stock Out" else "Medium"}
                       for i in inventory if i["restock"] > 0]
    return {"detections": detections, "metrics": metrics, "planogram": plan, "prices": prices,
            "inventory": inventory, "issues": issues, "recommendations": recommendations}


def load_font(size):
    try:
        from matplotlib import font_manager
        return ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), size)
    except Exception:
        return ImageFont.load_default(size)


def annotate(image, detections, out_path):
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    line = max(3, img.width // 300)
    font = load_font(max(12, img.width // 75))
    for d in detections:
        color = COLORS[d["status"]]
        x1, y1, x2, y2 = d["box"]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line)
        text = f"{d.get('slot', '')} {'EMPTY' if d['status'] == 'empty' else d['label']}"
        tw, th = draw.textbbox((0, 0), text, font=font)[2:]
        ty = max(y1 - th - 6, 0)
        draw.rectangle([x1, ty, x1 + tw + 8, ty + th + 6], fill=color)
        draw.text((x1 + 4, ty + 1), text, fill="white", font=font)
    img.save(out_path, quality=92)
