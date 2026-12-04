==================================================
AI SEE YOU - TRAFFIC SAFETY BACKEND & DASHBOARD
==================================================

1. โครงสร้างโฟลเดอร์ที่ต้องมีหลังแตกไฟล์
--------------------------------------------------
โปรเจกต์/
├── models/
│   ├── vehicle_yoloworld_bmd45_best.pt
│   └── helmet_yoloworld_head2cls_best.pt
├── templates/
│   └── traffic-safety-dashboard.html
├── .gitignore
├── main.py
├── requirements.txt
└── README.txt

* หมายเหตุ: หากไฟล์โมเดล .pt ไม่ได้อยู่ในโฟลเดอร์ models/ ให้ย้ายเข้าไปวางให้ตรงชื่อตามด้านบนก่อนรัน


2. ขั้นตอนการติดตั้งและรัน (Windows PowerShell / CMD)
--------------------------------------------------
1) เปิด Terminal / PowerShell ในโฟลเดอร์หลักของโปรเจกต์ (ที่เดียวกับ main.py)
2) สร้าง Virtual Environment:
   python -m venv venv
3) เปิดใช้งาน Virtual Environment:
   .\venv\Scripts\Activate
   (ถ้าติด Execution Policy ใน PowerShell ให้รัน: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass แล้วค่อยรัน .\venv\Scripts\Activate อีกครั้ง)
4) ติดตั้งไลบรารีทั้งหมด:
   pip install -r requirements.txt
5) รันเซิร์ฟเวอร์ FastAPI:
   uvicorn main:app --reload
6) เปิดเบราว์เซอร์ไปที่:
   http://127.0.0.1:8000


