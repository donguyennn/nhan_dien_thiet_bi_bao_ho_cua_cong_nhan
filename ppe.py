from ultralytics import YOLO
import cv2
import os
from datetime import datetime

# 1. Model PPE
model = YOLO("best.pt")

# 2. Đường dẫn video
video_path = "ctj.mp4"

# 3. Thư mục lưu ảnh vi phạm
save_dir = "violations"
os.makedirs(save_dir, exist_ok=True)

# 4. PPE bắt buộc (theo label thực tế)
required_ppe = {"hardhat", "safety vest", "mask"}

# 5. Biến lưu thời điểm lần cuối đã lưu ảnh
last_save_time = None
save_interval = 5  # giây

# 6. Mở video
cap = cv2.VideoCapture(video_path)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    violation_found = False

    for result in results:
        boxes = result.boxes
        names = model.names
        person_ppe = {}
        person_boxes = {}

        for box in boxes:
            cls_id = int(box.cls[0])
            label = names[cls_id].lower()
            conf = float(box.conf[0])
            if conf < 0.5:  
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Vẽ khung
            color = (0, 255, 0)
            if "no" in label:
                color = (0, 0, 255)  # đỏ nếu không PPE
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            if "person" in label:
                pid = len(person_ppe) + 1
                person_ppe[pid] = set()
                person_boxes[pid] = (x1, y1, x2, y2)
            elif any(ppe in label for ppe in required_ppe):
                if len(person_ppe) > 0:
                    person_ppe[list(person_ppe.keys())[-1]].add(label)

        for pid, ppe_set in person_ppe.items():
            missing = required_ppe - ppe_set
            if missing:
                violation_found = True
                x1, y1, x2, y2 = person_boxes[pid]
                cv2.putText(frame, f"Thieu: {', '.join(missing)}", (x1, y2 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # Chỉ lưu khi có vi phạm & đã qua 5 giây từ lần trước
    if violation_found:
        now = datetime.now()
        if last_save_time is None or (now - last_save_time).total_seconds() >= save_interval:
            timestamp = now.strftime("%Y%m%d_%H%M%S")
            save_path = os.path.join(save_dir, f"phathienvipham_{timestamp}.jpg")
            cv2.imwrite(save_path, frame)
            print(f"Ảnh vi phạm đã lưu: {save_path}")
            last_save_time = now

    # Giảm kích thước khung hiển thị video (ví dụ còn 60%)
    frame_resized = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
    cv2.imshow("PPE Detection", frame_resized)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
