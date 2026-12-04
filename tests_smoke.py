"""End-to-end test with stand-in models (no downloads). Checks logic and wiring, not model accuracy."""
import io, json, os, sys, tempfile
_tmp = tempfile.mkdtemp()
os.environ["SHELF_DB"] = os.path.join(_tmp, "t.db")
os.environ["SHELF_REFS"] = os.path.join(_tmp, "refs")
os.environ["SHELF_PRELOAD"] = "0"
from PIL import Image
from fastapi.testclient import TestClient
from app import main, ml_pipeline as ml, compliance_engine as ce, sample_data as sd

GT = ["P001","P001","P002","P002","P004","P004","P003",None,"P005","P005",None,None]
PRICES = [(200,405,40),(600,405,45),(1000,405,40),(1400,405,40),(400,825,20),(1200,825,20)]
class Det:
    def detect(self, img): return []          # forces the sample fallback
class Rec:
    def match(self, crops):
        it = iter([g for g in GT if g]); return [(next(it), 0.99) for _ in crops]
class Ocr:
    def read(self, img):
        return [(f"₹{p}", 0.99, [x-50, y+10, x+50, y+45]) for x, y, p in PRICES] + [("SYNTHETIC TEST SHELF S1", .9, [20,20,400,45])]
main.pipeline._models.update(detector=Det(), recognizer=Rec(), ocr=Ocr())
c = TestClient(main.app)
r = c.post("/api/inspect"); assert r.status_code == 200, r.text
d = r.json(); m = d["metrics"]
assert [p["state"] for p in d["planogram"]] == ["Compliant","Compliant","Misplaced","Misplaced","Compliant","Empty"], d["planogram"]
assert m["planogram_compliance"] == 50.0 and m["price_accuracy"] == 80.0, m
assert m["availability"] == 75.0 and m["occupancy"] == 75.0, m
inv = {i["product"]: (i["detected"], i["status"], i["restock"]) for i in d["inventory"]}
assert inv["Sprite"] == (1,"Low Stock",1) and inv["Kurkure"] == (0,"Stock Out",2), inv
assert m["row_health"] == {"A":"Low Stock","B":"Stock Out"}
for url in ["/", d["annotated_url"], d["original_url"], f"/api/inspection/{d['id']}", "/api/inventory",
            "/api/planogram/S1", f"/api/pricing/{d['id']}", "/api/analytics", f"/api/reports/{d['id']}", "/api/health"]:
    assert c.get(url).status_code == 200, url
assert c.get("/api/inspection/999").status_code == 404
assert c.get("/api/planogram/ZZ").status_code == 404
assert c.post("/api/inspect", files={"file": ("x.jpg", b"junk", "image/jpeg")}).status_code == 400
# uploads never use the sample fallback; an empty detection result must not look healthy
u = c.post("/api/inspect", files={"file": ("s.jpg", open(main.SAMPLE,"rb"), "image/jpeg")}).json()
assert u["meta"]["detection_source"] == "yolo" and u["metrics"]["availability"] == 0 and u["metrics"]["price_accuracy"] is None
for text, want in {"₹40":40,"Rs. 45":45,"Rs45/-":45,"INR 20":20,"MRP: ₹40":40,"40":40,"740":40,"₹240":240,"F20":20}.items():
    assert ml.parse_price(text)[0] == want, (text, ml.parse_price(text))
assert ml.parse_price("250 ml") is None and ml.parse_price("Coca-Cola") is None
assert ml.map_class("Empty Shelves") == "empty_space" and ml.map_class("Magical Products") == "product"
poly = [[0,0],[10,0],[10,5],[0,5]]
assert ml.normalise_ocr([{"rec_texts":["a"],"rec_scores":[.9],"rec_polys":[poly]}]) == ml.normalise_ocr([[[poly,("a",.9)]]])

# Dynamic catalog & planogram management (no retraining)
cat = c.get("/api/catalog")
assert cat.status_code == 200 and len(cat.json()["products"]) == 6, cat.text
buf = io.BytesIO(); Image.new("RGB", (64, 64), "#123456").save(buf, format="JPEG"); buf.seek(0)
reg = c.post("/api/catalog/products",
             data={"name": "Maggi", "price": "14", "expected_qty": "3", "shelf_id": "S2", "slot": "A1"},
             files=[("files", ("maggi.jpg", buf, "image/jpeg"))])
assert reg.status_code == 200, reg.text
p7 = reg.json()
assert p7["sku"] == "P007" and len(p7["refs"]) == 1 and p7["slots"] == [{"shelf_id": "S2", "slot": "A1"}], p7
assert c.get(p7["refs"][0]["url"]).status_code == 200
# Register from an existing detection crop
det_id = d["detections"][0]["id"]
reg2 = c.post("/api/catalog/products",
              data={"name": "CustomDrink", "sku": "DRK-1", "price": "30", "expected_qty": "2",
                    "inspection_id": str(d["id"]), "detection_id": str(det_id)})
assert reg2.status_code == 200 and reg2.json()["sku"] == "DRK-1" and len(reg2.json()["refs"]) == 1, reg2.text
# Update product & add/remove extra reference photo
upd = c.put("/api/catalog/products/DRK-1", json={"name": "CustomDrink 500ml", "price": 35, "expected_qty": 4})
assert upd.status_code == 200 and upd.json()["price"] == 35 and upd.json()["expected_qty"] == 4
buf.seek(0)
add_ref = c.post("/api/catalog/products/DRK-1/refs", files=[("files", ("extra.jpg", buf, "image/jpeg"))])
assert add_ref.status_code == 200 and len(add_ref.json()["refs"]) == 2
ref_name = add_ref.json()["refs"][0]["filename"]
del_ref = c.delete(f"/api/catalog/products/DRK-1/refs/{ref_name}")
assert del_ref.status_code == 200 and len(del_ref.json()["refs"]) == 1
# Planogram update & delete product cleanup
pl = c.put("/api/planogram/S2", json={"slots": {"A1": "P007", "A2": "DRK-1"}})
assert pl.status_code == 200 and pl.json()["slots"] == {"A1": "P007", "A2": "DRK-1"}
assert c.delete("/api/catalog/products/DRK-1").status_code == 200
assert c.get("/api/catalog").json()["shelves"]["S2"] == {"A1": "P007"}

print("ALL SMOKE TESTS PASSED"); print(json.dumps(m))
