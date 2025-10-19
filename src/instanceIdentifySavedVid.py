from ultralytics import YOLO
import cv2

YOLO_PATH = '../models/yolo11n.pt'
OUTPUT_PATH = '../results/output.mp4'

def main():
    # use video source and yolo model instantiation
    video_source = "../testingMedia/saddam.mp4"
    yolo_model = YOLO(YOLO_PATH)
    # for a webcam, just do 0 instead of video path.
    cap = cv2.VideoCapture(video_source)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (frame_width, frame_height))
    if not cap.isOpened():
        print("CV2 is broken")
        exit()
        
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # run yolo model on frame
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        results = yolo_model(frame)
        for result in results:
            boxes = result.boxes
            for box in boxes:
                class_id = int(box.cls[0])
                
                if yolo_model.names[class_id] == 'person':
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    
        out.write(annotated_frame)
        
        
    cap.release()
    out.release()
    cv2.destroyAllWindows()
        
if __name__ == "__main__":
    main()