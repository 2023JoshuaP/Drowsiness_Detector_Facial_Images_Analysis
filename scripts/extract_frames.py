import cv2
import os

DATASET_DIR = r"D:\Detector Somnolencia\DSM_Dataset-HDTV720"
OUTPUT_DIR = "data_frames"
FRAME_INTERVAL = 10

os.makedirs(OUTPUT_DIR, exist_ok=True)

for category in os.listdir(DATASET_DIR):
    category_path = os.path.join(DATASET_DIR, category)
    if not os.path.isdir(category_path):
        continue

    for gender in os.listdir(category_path):
        gender_path = os.path.join(category_path, gender)
        if not os.path.isdir(gender_path):
            continue

        hdtv_path = os.path.join(gender_path, "HDTV720")
        if not os.path.isdir(hdtv_path):
            print(f"No se encontró carpeta HDTV720 en {gender_path}")
            continue

        for video_file in os.listdir(hdtv_path):
            if not video_file.endswith(".mp4"):
                continue

            video_path = os.path.join(hdtv_path, video_file)
            output_subdir = os.path.join(OUTPUT_DIR, category, gender)
            os.makedirs(output_subdir, exist_ok=True)

            print(f"Procesando: {video_path}")
            cap = cv2.VideoCapture(video_path)
            frame_count = 0
            saved_count = 0

            if not cap.isOpened():
                print(f"No se pudo abrir el video: {video_path}")
                continue

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_count % FRAME_INTERVAL == 0:
                    frame_filename = f"{category}_{gender}_{video_file[:-4]}_{saved_count:05d}.jpg"
                    frame_path = os.path.join(output_subdir, frame_filename)
                    cv2.imwrite(frame_path, frame)
                    saved_count += 1

                frame_count += 1

            cap.release()
            print(f"✅ {video_file} → {saved_count} frames guardados.\n")

print("Extracción de frames completada.")