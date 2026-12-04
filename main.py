import os
import cv2
from fastapi import FastAPI, Request, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from PIL import Image
from ultralytics import YOLO, YOLOWorld

app = FastAPI(title="Traffic Safety API - AI See You")
templates = Jinja2Templates(directory="templates")

# กำหนดเส้นทางโฟลเดอร์โมเดลตามที่เราจัดระเบียบไว้
HERE = os.path.dirname(os.path.abspath(__file__))
VEH_MODEL_PATH = os.path.join(HERE, "models", "vehicle_yoloworld_bmd45_best.pt")
HEL_MODEL_PATH = os.path.join(HERE, "models", "helmet_yoloworld_head2cls_best.pt")

HELMET_LABELS = {0: "helmet", 1: "no_helmet"}
ALLOWED_IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp")
ALLOWED_VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".webm")

# หมายเหตุ: helmet_correct = With Helmet, helmet_incorrect = Without Helmet (ชื่อ key คงเดิมเพื่อไม่ให้ Frontend พัง)
# โหลดโมเดล AI เตรียมไว้ตอนเปิดเซิร์ฟเวอร์
print("Loading AI Models...")
veh_model = YOLO(VEH_MODEL_PATH)
hel_model = YOLOWorld(HEL_MODEL_PATH)

# ค้นหา index ของ class รถสองล้อ (two-wheeler)
two_wheeler_classes = [
    k for k, v in veh_model.names.items()
    if str(v).lower().replace("_", "-") == "two-wheeler"
]
print(f"Models loaded successfully! Two-wheeler class IDs: {two_wheeler_classes}")


def run_detection_on_image(img: Image.Image, veh_imgsz: int = 1280, hel_conf: float = 0.25):
    W, H = img.size

    # รันโมเดลตรวจจับรถ
    res = veh_model.predict(img, imgsz=veh_imgsz, conf=0.25, verbose=False)[0]
    vehicles, motos = [], []

    for b in res.boxes:
        c = int(b.cls)
        x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
        item = {
            "class": veh_model.names[c],
            "conf": round(float(b.conf), 4),
            "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
        }
        vehicles.append(item)
        if c in two_wheeler_classes and (x2 - x1) >= 8 and (y2 - y1) >= 8:
            motos.append(item)

    # ครอปรูปรถสองล้อเพื่อเช็กหมวกกันน็อก
    for item in motos:
        x1, y1, x2, y2 = item["box"]
        w, h = x2 - x1, y2 - y1
        cx1, cx2 = max(0.0, x1 - 0.25 * w), min(float(W), x2 + 0.25 * w)
        cy1, cy2 = max(0.0, y1 - 0.6 * h), min(float(H), y2 + 0.1 * h)
        crop = img.crop((int(cx1), int(cy1), int(cx2), int(cy2)))
        cw, ch = crop.size
        head = {"label": "unknown", "conf": None, "box": None}

        if cw >= 8 and ch >= 8:
            sc = 640.0 / max(cw, ch)
            crop = crop.resize(
                (max(1, int(cw * sc)), max(1, int(ch * sc))),
                Image.LANCZOS
            )
            hres = hel_model.predict(crop, imgsz=640, conf=hel_conf, verbose=False)[0]
            best = None
            for hb in hres.boxes:
                if best is None or float(hb.conf) > float(best.conf):
                    best = hb
            if best is not None:
                hx1, hy1, hx2, hy2 = [float(v) for v in best.xyxy[0].tolist()]
                head = {
                    "label": HELMET_LABELS[int(best.cls)],
                    "conf": round(float(best.conf), 4),
                    "box": [
                        round(cx1 + hx1 / sc, 1), round(cy1 + hy1 / sc, 1),
                        round(cx1 + hx2 / sc, 1), round(cy1 + hy2 / sc, 1)
                    ]
                }
        item["helmet"] = head

    helmet_counts = {"helmet": 0, "no_helmet": 0, "unknown": 0}
    for m in motos:
        helmet_counts[m["helmet"]["label"]] += 1

    by_class = {}
    for v in vehicles:
        by_class[v["class"]] = by_class.get(v["class"], 0) + 1

    return len(vehicles), len(motos), helmet_counts, by_class


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request, "traffic-safety-dashboard.html")


# Endpoint รองรับการวิเคราะห์ทั้งไฟล์ภาพและวิดีโอ
@app.post("/api/predict")
async def predict_traffic_media(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="ไม่พบชื่อไฟล์ที่อัปโหลด")

    filename_lower = file.filename.lower()
    is_image = filename_lower.endswith(ALLOWED_IMAGE_EXT)
    is_video = filename_lower.endswith(ALLOWED_VIDEO_EXT)

    if not (is_image or is_video):
        raise HTTPException(
            status_code=400,
            detail="รองรับเฉพาะไฟล์ภาพ (.jpg, .jpeg, .png, .webp) และวิดีโอ (.mp4, .avi, .mov, .mkv, .webm) เท่านั้น"
        )

    temp_file_path = f"temp_{os.path.basename(file.filename)}"

    try:
        file_data = await file.read()
        if not file_data:
            raise HTTPException(status_code=400, detail="ไฟล์ที่อัปโหลดว่างเปล่า")

        with open(temp_file_path, "wb") as f:
            f.write(file_data)

        # --- กรณีเป็นไฟล์วิดีโอ (ปรับจูนสำหรับ 1080p 30 FPS) ---
        if is_video:
            cap = cv2.VideoCapture(temp_file_path)
            if not cap.isOpened():
                raise HTTPException(status_code=400, detail="ไม่สามารถเปิดไฟล์วิดีโอได้ ไฟล์อาจเสียหาย")

            frame_idx = 0
            skip_frames = 15  # 30 FPS ข้ามทุก 15 เฟรม (~2 เฟรม/วินาที)
            processed_frames_count = 0

            total_motos_sum = 0
            total_helmet_correct = 0
            total_helmet_incorrect = 0
            total_helmet_unknown = 0
            total_by_class = {}

            try:
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break

                    if frame_idx % skip_frames == 0:
                        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        img = Image.fromarray(img_rgb)

                        # ย่อขนาดเฟรมลงครึ่งหนึ่งเพื่อเร่งความเร็วในคลิปความละเอียดสูง
                        new_w = max(1, img.width // 2)
                        new_h = max(1, img.height // 2)
                        img = img.resize((new_w, new_h), Image.BILINEAR)

                        _, m_count, h_counts, by_cls = run_detection_on_image(
                            img, veh_imgsz=640, hel_conf=0.15
                        )

                        total_motos_sum += m_count
                        total_helmet_correct += h_counts["helmet"]
                        total_helmet_incorrect += h_counts["no_helmet"]
                        total_helmet_unknown += h_counts["unknown"]

                        for k, v in by_cls.items():
                            total_by_class[k] = total_by_class.get(k, 0) + v

                        processed_frames_count += 1

                    frame_idx += 1
            finally:
                cap.release()

            if processed_frames_count == 0:
                raise HTTPException(status_code=400, detail="ไม่สามารถอ่านเฟรมจากไฟล์วิดีโอได้")

            # คัดเฉพาะคลาสที่ค่าเฉลี่ยต่อเฟรมปัดเศษแล้วมากกว่า 0 เพื่อไม่ให้คลาสที่โผล่แวบเดียวดึงยอดรวมเพี้ยน
            by_class = {}
            for k, v in total_by_class.items():
                avg_cls = round(v / processed_frames_count)
                if avg_cls > 0:
                    by_class[k] = avg_cls

            detected_breakdown = [{"type": k, "count": v} for k, v in by_class.items()]
            if not detected_breakdown and total_motos_sum > 0:
                avg_motos = max(1, round(total_motos_sum / processed_frames_count))
                detected_breakdown = [{"type": "Two-wheeler", "count": avg_motos}]
                by_class = {"Two-wheeler": avg_motos}

            total_vehicles = sum(item["count"] for item in detected_breakdown)
            correct_helmet = round(total_helmet_correct / processed_frames_count)
            incorrect_helmet = round(total_helmet_incorrect / processed_frames_count)
            unknown_helmet = round(total_helmet_unknown / processed_frames_count)
            motorcycles_total = round(total_motos_sum / processed_frames_count)

            traffic_density = "Low"
            if total_vehicles > 20:
                traffic_density = "High"
            elif total_vehicles > 10:
                traffic_density = "Medium"

            total_checked = correct_helmet + incorrect_helmet
            correct_percent = round((correct_helmet / total_checked) * 100, 1) if total_checked > 0 else 0
            incorrect_percent = round((incorrect_helmet / total_checked) * 100, 1) if total_checked > 0 else 0

            return {
                "status": "success",
                "media_type": "video",
                "filename": file.filename,
                "summary": {
                    "total_vehicles": total_vehicles,
                    "traffic_density": traffic_density,
                    "helmet_correct": correct_helmet,
                    "helmet_incorrect": incorrect_helmet,
                    "helmet_unknown": unknown_helmet,
                    "motorcycles_total": motorcycles_total,
                    "processed_frames": processed_frames_count,
                    "vehicle_types_count": len(detected_breakdown)
                },
                "helmet_ratio": {
                    "correct_percent": correct_percent,
                    "incorrect_percent": incorrect_percent
                },
                "detected_breakdown": detected_breakdown
            }

        # --- กรณีเป็นไฟล์รูปภาพ ---
        try:
            with Image.open(temp_file_path) as opened_img:
                img = opened_img.convert("RGB")
        except Exception:
            raise HTTPException(status_code=400, detail="ไฟล์รูปภาพเสียหายหรือไม่ถูกต้อง")

        total_vehicles, moto_count, helmet_counts, by_class = run_detection_on_image(
            img, veh_imgsz=1280, hel_conf=0.25
        )

        traffic_density = "Low"
        if total_vehicles > 20:
            traffic_density = "High"
        elif total_vehicles > 10:
            traffic_density = "Medium"

        correct_helmet = helmet_counts["helmet"]
        incorrect_helmet = helmet_counts["no_helmet"]
        total_checked = correct_helmet + incorrect_helmet

        correct_percent = round((correct_helmet / total_checked) * 100, 1) if total_checked > 0 else 0
        incorrect_percent = round((incorrect_helmet / total_checked) * 100, 1) if total_checked > 0 else 0

        detected_breakdown = [{"type": k, "count": v} for k, v in by_class.items()]
        if not detected_breakdown:
            detected_breakdown = [{"type": "Two-wheeler", "count": moto_count}]

        return {
            "status": "success",
            "media_type": "image",
            "filename": file.filename,
            "summary": {
                "total_vehicles": total_vehicles,
                "traffic_density": traffic_density,
                "helmet_correct": correct_helmet,
                "helmet_incorrect": incorrect_helmet,
                "helmet_unknown": helmet_counts["unknown"],
                "motorcycles_total": moto_count,
                "vehicle_types_count": len(by_class)
            },
            "helmet_ratio": {
                "correct_percent": correct_percent,
                "incorrect_percent": incorrect_percent
            },
            "detected_breakdown": detected_breakdown
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"เกิดข้อผิดพลาดระหว่างประมวลผล: {str(e)}")
    finally:
        if os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
            except OSError:
                pass