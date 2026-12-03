from auto_shelf import analyze as auto_analyze
import os
import sqlite3
import base64
import io
import tempfile
import threading
import json
import math
import time

from pathlib import Path
from collections import Counter

from flask import (
    Flask,
    request,
    jsonify,
    render_template,
    send_file,
    Response
)

import cv2
import numpy as np
import torch

from ultralytics import YOLO


# =====================================================
# APPLICATION CONFIGURATION
# =====================================================

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024

ROOT = Path(__file__).resolve().parent

DB = ROOT / "inventory.db"

PRODUCT_MODEL_PATH = ROOT / "models" / "product_best.pt"

SHELF_MODEL_PATH = ROOT / "models" / "shelf_best.pt"

DEVICE = 0 if torch.cuda.is_available() else "cpu"

PRODUCT_CONFIDENCE = 0.15

SHELF_CONFIDENCE = 0.15

PRODUCT_IMAGE_SIZE = 960

SHELF_IMAGE_SIZE = 960

BRANDS = [
    "Coca-Cola",
    "Pepsi",
    "Fanta",
    "Sprite"
]

COLORS = {
    "Coca-Cola": (0, 0, 255),
    "Pepsi": (255, 100, 0),
    "Fanta": (0, 165, 255),
    "Sprite": (0, 200, 0)
}

lock = threading.Lock()

product_model = None

shelf_model = None


# =====================================================
# DATABASE
# =====================================================

def db():

    connection = sqlite3.connect(DB, timeout=30)

    connection.row_factory = sqlite3.Row

    return connection


def initialize_database():

    with db() as connection:

        connection.executescript("""

            CREATE TABLE IF NOT EXISTS products(
                name TEXT PRIMARY KEY,
                capacity INTEGER,
                warehouse INTEGER,
                threshold INTEGER,
                price REAL
            );

            CREATE TABLE IF NOT EXISTS scans(
                id INTEGER PRIMARY KEY,
                created TEXT DEFAULT CURRENT_TIMESTAMP,
                counts TEXT,
                total INTEGER
            );

            CREATE TABLE IF NOT EXISTS sales(
                name TEXT,
                day TEXT,
                units INTEGER
            );

        """)

        columns = [
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(scans)"
            )
        ]

        if "shelf_data" not in columns:

            connection.execute(
                "ALTER TABLE scans ADD COLUMN "
                "shelf_data TEXT DEFAULT '{}'"
            )


initialize_database()

with db() as c:
    c.execute("CREATE TABLE IF NOT EXISTS planogram(name TEXT PRIMARY KEY,x1 REAL,y1 REAL,x2 REAL,y2 REAL)")


# =====================================================
# MODEL LOADING
# =====================================================

def load_models():

    global product_model
    global shelf_model

    if not PRODUCT_MODEL_PATH.exists():

        raise FileNotFoundError(
            "models/product_best.pt was not found."
        )

    if not SHELF_MODEL_PATH.exists():

        raise FileNotFoundError(
            "models/shelf_best.pt was not found."
        )

    if product_model is None:

        print("Loading product detection model...")

        product_model = YOLO(
            str(PRODUCT_MODEL_PATH)
        )

        print(
            "Product classes:",
            product_model.names
        )

    if shelf_model is None:

        print("Loading shelf detection model...")

        shelf_model = YOLO(
            str(SHELF_MODEL_PATH)
        )

        print(
            "Shelf classes:",
            shelf_model.names
        )


# =====================================================
# PRODUCT NAME NORMALIZATION
# =====================================================

def normalize_brand(name):

    value = str(name).lower().strip()

    value = value.replace("-", " ")

    if (
        "coca cola" in value
        or "coco cola" in value
        or "coke" in value
    ):
        return "Coca-Cola"

    if "pepsi" in value:
        return "Pepsi"

    if "fanta" in value:
        return "Fanta"

    if "sprite" in value:
        return "Sprite"

    return str(name)


# =====================================================
# DRAW DETECTION BOXES
# =====================================================

def draw_box(image, coordinates, label, color):

    x1, y1, x2, y2 = map(int, coordinates)

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    font = cv2.FONT_HERSHEY_SIMPLEX

    text_size, baseline = cv2.getTextSize(
        label,
        font,
        0.45,
        1
    )

    text_width, text_height = text_size

    label_y = max(text_height + 6, y1)

    cv2.rectangle(
        image,
        (x1, label_y - text_height - 6),
        (x1 + text_width + 6, label_y),
        color,
        -1
    )

    cv2.putText(
        image,
        label,
        (x1 + 3, label_y - 4),
        font,
        0.45,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )


# =====================================================
# DUAL MODEL DETECTION ENGINE
# =====================================================

def analyze_frame(
    frame,
    confidence=PRODUCT_CONFIDENCE,
    image_size=PRODUCT_IMAGE_SIZE,
    show_gaps=True
):

    start_time = time.perf_counter()

    with lock:

        load_models()

        # Product detection
        product_result = product_model.predict(
            source=frame,
            conf=confidence,
            imgsz=image_size,
            iou=0.45,
            device=DEVICE,
            max_det=1000,
            verbose=False
        )[0]

        # Shelf detection
        shelf_result = shelf_model.predict(
            source=frame,
            conf=SHELF_CONFIDENCE,
            imgsz=SHELF_IMAGE_SIZE,
            iou=0.45,
            device=DEVICE,
            max_det=1000,
            verbose=False
        )[0]

    annotated = frame.copy()

    counts = Counter()

    detections = []

    empty_spaces = 0

    occupied_positions = 0

    shelf_detections = []

    # -------------------------------------------------
    # Process product detections
    # -------------------------------------------------

    for box in product_result.boxes:

        class_id = int(box.cls.item())

        score = float(box.conf.item())

        name = normalize_brand(
            product_result.names[class_id]
        )

        if name not in BRANDS:
            continue

        coordinates = (
            box.xyxy[0]
            .cpu()
            .numpy()
            .astype(int)
            .tolist()
        )

        counts[name] += 1

        color = COLORS.get(
            name,
            (255, 255, 255)
        )

        label = f"{name} {score:.2f}"

        draw_box(
            annotated,
            coordinates,
            label,
            color
        )

        detections.append({
            "name": name,
            "confidence": round(score, 3),
            "box": coordinates
        })

    # -------------------------------------------------
    # Process shelf detections
    # -------------------------------------------------

    for box in shelf_result.boxes:

        class_id = int(box.cls.item())

        score = float(box.conf.item())

        name = str(
            shelf_result.names[class_id]
        ).lower().strip().replace("-", "_")

        coordinates = (
            box.xyxy[0]
            .cpu()
            .numpy()
            .astype(int)
            .tolist()
        )

        if name in [
            "empty_space", "empty_shelf", "empty shelf", "empty-slot", "empty_slot", "gap",
            "empty space",
            "empty",
            "missing"
        ]:

            empty_spaces += 1

            if show_gaps:

                draw_box(
                    annotated,
                    coordinates,
                    f"Possible Gap {score:.2f}",
                    (180, 0, 180)
                )

        elif name in [
            "occupied_product",
            "occupied product",
            "product"
        ]:

            occupied_positions += 1

        else:
            continue

        shelf_detections.append({
            "name": name,
            "confidence": round(score, 3),
            "box": coordinates
        })

    # -------------------------------------------------
    # Estimated shelf availability
    # -------------------------------------------------

    total_positions = (
        empty_spaces + occupied_positions
    )

    availability = None

    if total_positions > 0:

        availability = round(
            occupied_positions
            / total_positions * 100,
            2
        )

    processing_time = (
        time.perf_counter() - start_time
    )

    fps = round(
        1 / max(processing_time, 0.000001),
        2
    )

    return {
        "counts": dict(counts),
        "total": sum(counts.values()),
        "empty_spaces": empty_spaces,
        "occupied_positions": occupied_positions,
        "total_positions": total_positions,
        "availability": availability,
        "detections": detections,
        "shelf_detections": shelf_detections,
        "processing_ms": round(
            processing_time * 1000,
            2
        ),
        "fps": fps,
        "image": annotated
    }


# =====================================================
# HOME PAGE
# =====================================================


def shelf_plan():
    with db() as c:
        return [dict(r) for r in c.execute("SELECT * FROM planogram")]

@app.get("/api/planogram")
def get_plan():
    return jsonify(shelf_plan())

@app.post("/api/planogram")
def set_plan():
    try:
        d = request.get_json()
        name = d["name"]
        x1,y1,x2,y2 = [float(d[k])/100 for k in ("x1","y1","x2","y2")]
        if name not in BRANDS or not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError("Invalid brand or region percentages")
        with db() as c:
            if not c.execute("SELECT 1 FROM products WHERE name=?", (name,)).fetchone():
                raise ValueError("Configure inventory capacity for this brand first")
            for r in c.execute("SELECT * FROM planogram WHERE name != ?", (name,)):
                if min(x2,r['x2']) > max(x1,r['x1']) and min(y2,r['y2']) > max(y1,r['y1']):
                    raise ValueError("Regions must not overlap")
            c.execute("INSERT OR REPLACE INTO planogram VALUES(?,?,?,?,?)", (name,x1,y1,x2,y2))
        return jsonify(ok=True)
    except Exception as e:
        return jsonify(error=str(e)),400

@app.delete("/api/planogram/<path:name>")
def delete_plan(name):
    with db() as c:
        c.execute("DELETE FROM planogram WHERE name=?",(name,))
    return jsonify(ok=True)

def replenishment(image, detections, shelf_detections, use_plan):
    h,w = image.shape[:2]
    with db() as c:
        inventory = {r['name']:dict(r) for r in c.execute("SELECT * FROM products")}
    rows=[]
    for region in shelf_plan() if use_plan else []:
        name=region['name']
        if name not in inventory: continue
        p=inventory[name]; capacity=p['capacity']
        x1,y1,x2,y2=[int(region[k]*v) for k,v in zip(('x1','y1','x2','y2'),(w,h,w,h))]
        if x2<=x1 or y2<=y1: continue
        slots=[[] for _ in range(capacity)]
        visible=0; misplaced=0
        for d in detections:
            a,b,c,e=d['box']; cx=(a+c)/2; cy=(b+e)/2
            if x1<=cx<x2 and y1<=cy<y2:
                idx=min(capacity-1,int((cx-x1)*capacity/(x2-x1)))
                slots[idx].append(d['name'])
                if d['name']==name: visible+=1
                else: misplaced+=1
        empty=sum(not slot for slot in slots)
        shortage=max(0,capacity-visible)
        refill=min(shortage,empty,p['warehouse'])
        for i,slot in enumerate(slots):
            if slot: continue
            a=round(x1+i*(x2-x1)/capacity); b=round(x1+(i+1)*(x2-x1)/capacity)
            cv2.rectangle(image,(a,y1),(b,y2),(0,0,255),2)
            cv2.putText(image,"?",(a+2,min(y2,y1+20)),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,255),2)
        draw_box(image,(x1,y1,x2,y2),f"{name}: {shortage} short / {empty} possible slots",(0,140,220))
        rows.append(dict(name=name,capacity=capacity,visible=visible,shortage=shortage,empty_slots=empty,refill=refill,purchase=max(0,shortage-p['warehouse']),misplaced=misplaced))
    return rows

@app.get("/")
def home():

    return render_template("index.html")


# =====================================================
# MODEL INFORMATION
# =====================================================

@app.get("/api/model-info")
def model_info():

    return jsonify({

        "product_model": (
            PRODUCT_MODEL_PATH.exists()
        ),

        "shelf_model": (
            SHELF_MODEL_PATH.exists()
        ),

        "device": str(DEVICE),

        "gpu": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else "CPU"
        ),

        "classes": BRANDS,

        "product_confidence": PRODUCT_CONFIDENCE,

        "shelf_confidence": SHELF_CONFIDENCE,

        "product_image_size": PRODUCT_IMAGE_SIZE,

        "product_metrics": {
            "precision": 84.36,
            "recall": 69.91,
            "f1": 76.45,
            "map50": 77.71,
            "map50_95": 59.29
        },

        "shelf_metrics": {
            "precision": 54.99,
            "recall": 63.15,
            "f1": 58.79,
            "map50": 47.81,
            "map50_95": 24.08
        }

    })


# =====================================================
# INVENTORY STATE
# =====================================================

@app.get("/api/state")
def state():

    with db() as connection:

        products = [
            dict(row)
            for row in connection.execute(
                "SELECT * FROM products"
            )
        ]

        scans = [
            dict(row)
            for row in connection.execute(
                "SELECT * FROM scans "
                "ORDER BY id DESC LIMIT 30"
            )
        ]

    counts = (
        json.loads(scans[0]["counts"])
        if scans else {}
    )

    shelf_data = (
        json.loads(
            scans[0].get("shelf_data") or "{}"
        )
        if scans else {}
    )

    rows = []

    for product in products:

        name = product["name"]

        count = counts.get(name)

        capacity = product["capacity"]

        warehouse = product["warehouse"]

        threshold = product["threshold"]

        # A detected brand can be compared with its configured capacity.
        # Missing detections are unknown, not proof of zero stock.
        if count is None:
            gap = None
            refill = None
            status = "Not observed"
            percentage = None
            purchase = None
        else:
            gap = max(0, capacity - count)
            refill = min(gap, warehouse)
            purchase = max(0, gap - warehouse)
            percentage = round(min(100, count / capacity * 100), 2) if capacity > 0 else None

            if count == 0:
                status = "Out of stock"
            elif gap == 0:
                status = "Fully stocked"
            elif gap > 20 or (percentage is not None and percentage <= max(50, threshold)):
                status = "Low stock"
            elif percentage is not None and percentage < 80:
                status = "Medium stock"
            else:
                status = "Good stock"

        product.update({

            "count": count,

            "gap": gap,

            "status": status,

            "refill": refill,
            "availability": percentage,
            "purchase": purchase,
            "estimated": count is not None

        })

        rows.append(product)

    return jsonify(

        products=rows,

        scans=scans,

        model=PRODUCT_MODEL_PATH.exists(),

        shelf_model=SHELF_MODEL_PATH.exists(),

        shelf=shelf_data,

        device=str(DEVICE)

    )


# =====================================================
# ADD OR UPDATE PRODUCTS
# =====================================================

@app.post("/api/products")
def product():

    try:

        data = request.get_json()

        name = normalize_brand(
            data["name"].strip()
        )

        capacity = int(data["capacity"])

        warehouse = int(data["warehouse"])

        threshold = int(data["threshold"])

        price = float(data["price"])

        if name not in BRANDS:

            raise ValueError(
                "Supported products: "
                + ", ".join(BRANDS)
            )

        if not (

            capacity > 0

            and warehouse >= 0

            and 0 <= threshold <= 100

            and math.isfinite(price)

            and price >= 0

        ):

            raise ValueError(
                "Invalid product values"
            )

        with db() as connection:

            connection.execute(

                """
                INSERT OR REPLACE INTO products
                VALUES (?, ?, ?, ?, ?)
                """,

                (
                    name,
                    capacity,
                    warehouse,
                    threshold,
                    price
                )

            )

        return jsonify(ok=True)

    except Exception as error:

        return jsonify(
            error=str(error)
        ), 400


# =====================================================
# DELETE PRODUCT
# =====================================================

@app.delete("/api/products/<path:name>")
def delete(name):

    with db() as connection:

        connection.execute(

            "DELETE FROM products WHERE name=?",

            (name,)

        )

    return jsonify(ok=True)


# =====================================================
# READ IMAGE OR VIDEO
# =====================================================

def read_media(upload):

    raw = upload.read()

    if not raw:

        raise ValueError(
            "The uploaded file is empty."
        )

    frame = cv2.imdecode(

        np.frombuffer(raw, np.uint8),

        cv2.IMREAD_COLOR

    )

    if frame is not None:

        return [frame], False

    suffix = Path(
        upload.filename or ""
    ).suffix.lower()

    if suffix not in [
        ".mp4", ".avi", ".mov",
        ".mkv", ".webm", ".m4v"
    ]:

        suffix = ".mp4"

    with tempfile.NamedTemporaryFile(

        suffix=suffix,

        delete=False

    ) as temporary:

        temporary.write(raw)

        temporary_path = temporary.name

    capture = cv2.VideoCapture(
        temporary_path
    )

    frames = []

    try:

        if not capture.isOpened():

            raise ValueError(
                "Unable to open uploaded video."
            )

        total = int(
            capture.get(
                cv2.CAP_PROP_FRAME_COUNT
            )
        )

        if total > 0:

            indices = np.linspace(

                0,

                total - 1,

                min(12, total)

            ).astype(int)

            for index in indices:

                capture.set(

                    cv2.CAP_PROP_POS_FRAMES,

                    int(index)

                )

                success, frame = capture.read()

                if success:

                    frames.append(frame)

        else:

            for _ in range(12):

                success, frame = capture.read()

                if not success:
                    break

                frames.append(frame)

    finally:

        capture.release()

        if os.path.exists(temporary_path):

            os.unlink(temporary_path)

    if not frames:

        raise ValueError(
            "No readable video frames found."
        )

    return frames, True


# =====================================================
# SAVE SCAN
# =====================================================

def save_scan(counts, shelf_data):

    with db() as connection:

        connection.execute(

            """
            INSERT INTO scans(
                counts,
                total,
                shelf_data
            )
            VALUES (?, ?, ?)
            """,

            (
                json.dumps(counts),

                sum(counts.values()),

                json.dumps(shelf_data)
            )

        )


# =====================================================
# IMAGE AND VIDEO SCANNING
# =====================================================

@app.post("/api/scan")
def scan():

    try:

        if "file" not in request.files:

            return jsonify(
                error="Please upload an image or video."
            ), 400

        upload = request.files["file"]

        confidence = float(

            request.form.get(

                "confidence",

                PRODUCT_CONFIDENCE

            )

        )

        if not (
            math.isfinite(confidence)
            and 0.01 <= confidence <= 1
        ):

            raise ValueError(
                "Confidence must be between 0.01 and 1."
            )

        image_size = int(

            request.form.get(

                "imgsz",

                PRODUCT_IMAGE_SIZE

            )

        )

        if image_size not in [
            640, 960, 1280
        ]:

            image_size = PRODUCT_IMAGE_SIZE

        frames, video = read_media(upload)

        results = []

        for frame in frames:

            result = analyze_frame(

                frame,

                confidence=confidence,

                image_size=image_size

            )

            results.append(result)

        # Select the single frame with the highest
        # number of detected target products.

        best = max(

            results,

            key=lambda item: item["total"]

        )

        counts = best["counts"]

        shelf_data = auto_analyze(best['detections'], best['shelf_detections'])
        for gap in shelf_data['gaps']:
            draw_box(best['image'], gap['box'], f"Possible gap: {gap['quantity']} {gap['name']}", (0,0,255))

        success, buffer = cv2.imencode(

            ".jpg",

            best["image"],

            [cv2.IMWRITE_JPEG_QUALITY, 90]

        )

        if not success:

            raise ValueError(
                "Unable to encode detection image."
            )

        save_scan(counts, shelf_data)

        return jsonify(counts=counts,total=sum(counts.values()),image=base64.b64encode(buffer.tobytes()).decode(),frames=len(frames),shelf=shelf_data,empty_spaces=shelf_data['empty_spaces'],availability=shelf_data['availability'],note=('Sampled video frame. ' if video else '')+'Automatic estimates for visible shelf area; verify before restocking.')

    except Exception as error:

        print("Scan error:", error)

        return jsonify(

            error=str(error)

        ), 400


# =====================================================
# LIVE CAMERA
# =====================================================

camera_lock = threading.Lock()

live_data_lock = threading.Lock()

latest_live_data = {}


def generate_camera_frames():

    global latest_live_data

    if not camera_lock.acquire(blocking=False):

        return

    capture = None

    try:

        capture = cv2.VideoCapture(0)

        capture.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            1280
        )

        capture.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            720
        )

        if not capture.isOpened():

            print("Unable to open camera.")

            return

        while True:

            success, frame = capture.read()

            if not success:
                break

            result = analyze_frame(

                frame,

                confidence=PRODUCT_CONFIDENCE,

                image_size=PRODUCT_IMAGE_SIZE

            )

            annotated = result["image"]

            summary = {

                "counts": result["counts"],

                "total": result["total"],

                "empty_spaces": result["empty_spaces"],

                "occupied_positions": (
                    result["occupied_positions"]
                ),

                "availability": result["availability"],

                "fps": result["fps"],

                "processing_ms": result["processing_ms"]

            }

            with live_data_lock:

                latest_live_data = summary

            # Draw live statistics

            lines = [

                f"Products: {result['total']}",

                f"Possible gaps: {result['empty_spaces']}",

                f"Processing FPS: {result['fps']}",

                f"Device: {DEVICE}"

            ]

            for index, line in enumerate(lines):

                y = 30 + index * 27

                cv2.putText(

                    annotated,

                    line,

                    (15, y),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.65,

                    (0, 0, 0),

                    4

                )

                cv2.putText(

                    annotated,

                    line,

                    (15, y),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.65,

                    (255, 255, 255),

                    2

                )

            success, buffer = cv2.imencode(

                ".jpg",

                annotated

            )

            if not success:
                continue

            yield (

                b"--frame\r\n"

                b"Content-Type: image/jpeg\r\n\r\n"

                + buffer.tobytes()

                + b"\r\n"

            )

    except Exception as error:

        print("Camera error:", error)

    finally:

        if capture is not None:

            capture.release()

        with live_data_lock:

            latest_live_data = {}

        camera_lock.release()


@app.get("/video_feed")
def video_feed():

    return Response(

        generate_camera_frames(),

        mimetype=(
            "multipart/x-mixed-replace; "
            "boundary=frame"
        )

    )


@app.get("/api/live")
def live_statistics():

    with live_data_lock:

        return jsonify(latest_live_data)


# =====================================================
# SAVE LIVE CAMERA SNAPSHOT STATISTICS
# =====================================================

@app.post("/api/live/save")
def save_live():

    with live_data_lock:

        data = dict(latest_live_data)

    if not data:

        return jsonify(

            error="No live detection data available."

        ), 400

    shelf_data = {

        "empty_spaces": data["empty_spaces"],

        "occupied_positions": (
            data["occupied_positions"]
        ),

        "availability": data["availability"],

        "estimated": True

    }

    save_scan(

        data["counts"],

        shelf_data

    )

    return jsonify(ok=True)


# =====================================================
# SALES CSV UPLOAD
# =====================================================

@app.post("/api/sales")
def sales():

    import pandas as pd

    try:

        data = pd.read_csv(

            request.files["file"]

        )

        required = {
            "name", "day", "units"
        }

        if not required.issubset(data.columns):

            raise ValueError(

                "CSV must contain name, day and units."

            )

        data["day"] = pd.to_datetime(

            data["day"]

        ).dt.strftime("%Y-%m-%d")

        data["units"] = pd.to_numeric(

            data["units"]

        )

        if not (

            np.isfinite(data["units"]).all()

            and (data["units"] >= 0).all()

            and (data["units"] % 1 == 0).all()

        ):

            raise ValueError(

                "Units must be non-negative integers."

            )

        with db() as connection:

            connection.execute(

                "DELETE FROM sales"

            )

            connection.executemany(

                "INSERT INTO sales VALUES (?, ?, ?)",

                [

                    (

                        normalize_brand(row.name),

                        row.day,

                        int(row.units)

                    )

                    for row in data.itertuples(

                        index=False

                    )

                ]

            )

        return jsonify(ok=True)

    except Exception as error:

        return jsonify(

            error=str(error)

        ), 400


# =====================================================
# SALES FORECASTING
# =====================================================

@app.get("/api/forecast")
def forecast():

    import pandas as pd

    from sklearn.ensemble import (
        RandomForestRegressor
    )

    with db() as connection:

        data = pd.read_sql_query(

            "SELECT * FROM sales",

            connection

        )

    output = []

    for name, group in data.groupby("name"):

        group = (

            group.groupby("day")

            .units.sum()

            .sort_index()

        )

        dates = pd.to_datetime(group.index)

        y = list(group.values)

        X = [

            [

                dates[i].dayofweek,

                *y[i - 7:i]

            ]

            for i in range(7, len(y))

        ]

        if len(X) < 14:

            continue

        split = int(len(X) * 0.8)

        forecast_model = RandomForestRegressor(

            n_estimators=80,

            random_state=42

        )

        forecast_model.fit(

            X[:split],

            y[7:7 + split]

        )

        mae = float(

            np.mean(

                abs(

                    forecast_model.predict(
                        X[split:]
                    )

                    - np.array(
                        y[7 + split:]
                    )

                )

            )

        )

        forecast_model.fit(X, y[7:])

        future = []

        for day in pd.date_range(

            dates[-1] + pd.Timedelta(days=1),

            periods=30

        ):

            value = max(

                0,

                round(

                    forecast_model.predict(

                        [

                            [

                                day.dayofweek,

                                *y[-7:]

                            ]

                        ]

                    )[0]

                )

            )

            y.append(value)

            future.append({

                "day": str(day.date()),

                "units": value

            })

        output.append({

            "name": name,

            "mae": round(mae, 2),

            "future": future

        })

    return jsonify(output)


# =====================================================
# PDF AND EXCEL REPORTS
# =====================================================

@app.get("/api/report/<kind>")
def report(kind):

    inventory = state().get_json()

    rows = inventory["products"]

    buffer = io.BytesIO()

    if kind == "xlsx":

        import pandas as pd

        pd.DataFrame(rows).to_excel(

            buffer,

            index=False

        )

        mime = (

            "application/vnd.openxmlformats-"

            "officedocument.spreadsheetml.sheet"

        )

    elif kind == "pdf":

        from reportlab.platypus import (

            SimpleDocTemplate,

            Paragraph,

            Table,

            TableStyle,

            Spacer

        )

        from reportlab.lib.styles import (
            getSampleStyleSheet
        )

        from reportlab.lib import colors

        styles = getSampleStyleSheet()

        table_data = [

            [

                "Product",

                "Visible",

                "Capacity",

                "Refill",

                "Status"

            ]

        ]

        for product in rows:

            table_data.append([

                product["name"],

                str(product["count"]),

                product["capacity"],

                str(product["refill"]),

                product["status"]

            ])

        table = Table(table_data)

        table.setStyle(

            TableStyle([

                (

                    "BACKGROUND",

                    (0, 0),

                    (-1, 0),

                    colors.lightgrey

                ),

                (

                    "GRID",

                    (0, 0),

                    (-1, -1),

                    0.5,

                    colors.grey

                )

            ])

        )

        shelf = inventory.get("shelf", {})

        content = [

            Paragraph(

                "ShelfSense AI Inventory Report",

                styles["Title"]

            ),

            Spacer(1, 15),

            table,

            Spacer(1, 15),

            Paragraph(

                "Estimated empty spaces: "

                + str(
                    shelf.get(
                        "empty_spaces",
                        "Not scanned"
                    )
                ),

                styles["Normal"]

            ),

            Spacer(1, 8),

            Paragraph(

                "All computer vision counts are "
                "estimates of visible products.",

                styles["Normal"]

            )

        ]

        SimpleDocTemplate(buffer).build(

            content

        )

        mime = "application/pdf"

    else:

        return jsonify(

            error="Unknown report format"

        ), 400

    buffer.seek(0)

    return send_file(

        buffer,

        mimetype=mime,

        as_attachment=True,

        download_name="inventory." + kind

    )


# =====================================================
# START APPLICATION
# =====================================================

if __name__ == "__main__":

    print("\n" + "=" * 55)

    print("          SHELFSENSE AI - DUAL MODEL")

    print("=" * 55)

    print("Product model:", PRODUCT_MODEL_PATH)

    print("Shelf model  :", SHELF_MODEL_PATH)

    print("Device       :", DEVICE)

    if torch.cuda.is_available():

        print(

            "GPU          :",

            torch.cuda.get_device_name(0)

        )

    with lock:

        load_models()

    print("Server       : http://127.0.0.1:5005")

    print("Live camera  : http://127.0.0.1:5005/video_feed")

    print("=" * 55 + "\n")

    app.run(
        host="127.0.0.1",
        port=5005,
        debug=False,
        threaded=True,
        use_reloader=False
    )
