import cv2
import numpy as np
from ultralytics import YOLO

# --- 升级点 1：更换更强的模型 ---
# 建议先试 'yolov8m-pose.pt' (中等)。
# 如果你的英伟达电脑显卡好(3060以上)，可以直接上 'yolov8l-pose.pt' (最强，但最慢)
# 如果在 AMD 电脑上跑不动，改回 'yolov8n-pose.pt'
model_name = 'yolov8m-pose.pt' 

print(f"正在加载更强的模型: {model_name} ...")
model = YOLO(model_name)

# 视频路径
video_path = 'dance_video_1.mp4'
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("无法打开视频")
    exit()

print("开始追踪... 按 'q' 键退出")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 追踪逻辑
    results = model.track(frame, persist=True, verbose=False)

    if results[0].boxes.id is not None:
        track_ids = results[0].boxes.id.int().cpu().tolist()
        keypoints = results[0].keypoints.xy.cpu().numpy()

        for box_id, kpts in zip(track_ids, keypoints):
            # YOLO Pose 关键点索引:
            # 0:鼻 1:左眼 2:右眼 3:左耳 4:右耳
            # 5:左肩 6:右肩
            
            face_points = kpts[0:5]    # 头部5点
            shoulder_points = kpts[5:7] # 肩膀2点

            # 找出置信度不为0的有效点
            valid_face = face_points[np.sum(face_points, axis=1) > 0]
            valid_shoulder = shoulder_points[np.sum(shoulder_points, axis=1) > 0]

            cx, cy = None, None

            # --- 升级点 2：智能逻辑切换 ---
            
            # 策略 A: 如果能看到脸部特征（哪怕只有一个点，比如一只耳朵）
            if len(valid_face) > 0:
                cx = int(np.mean(valid_face[:, 0]))
                cy = int(np.mean(valid_face[:, 1]))
                color = (0, 255, 0) # 绿色代表：精准追踪到脸

            # 策略 B: 脸全丢了（长发遮挡/完全背对），但能看到肩膀
            elif len(valid_shoulder) == 2:
                # 算出肩膀中心
                sx = np.mean(valid_shoulder[:, 0])
                sy = np.mean(valid_shoulder[:, 1])
                
                # 算出肩膀宽度
                shoulder_width = np.linalg.norm(valid_shoulder[0] - valid_shoulder[1])
                
                # 几何推算：头通常在肩膀中心的正上方
                # 偏移量大概是肩膀宽度的 0.5 到 0.6 倍
                cx = int(sx)
                cy = int(sy - shoulder_width * 0.6) 
                
                color = (0, 255, 255) # 黄色代表：通过肩膀推算的头

            # 只有当计算出了 cx, cy 才画图
            if cx is not None and cy is not None:
                cv2.circle(frame, (cx, cy), 15, color, -1)
                cv2.putText(frame, f"ID: {box_id}", (cx - 10, cy - 25), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

    # --- 画面缩放显示 ---
    target_height = 800 
    h, w = frame.shape[:2]
    scale = target_height / h
    display_frame = cv2.resize(frame, (int(w * scale), target_height))

    cv2.imshow('Dance Face Tracker Pro', display_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()