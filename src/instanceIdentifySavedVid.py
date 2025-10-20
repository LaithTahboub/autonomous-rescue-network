from ultralytics import YOLO
from torchreid.reid.utils import FeatureExtractor
import torch
import cv2
import numpy as np
YOLO_PATH = '../models/yolo11n.pt'
OUTPUT_PATH = '../results/output.mp4'

EXTRACTOR = FeatureExtractor(
    model_name='osnet_x1_0',
    model_path='osnet_x1_0_ms_m_d_c.pth.tar',
    device='cuda' if torch.cuda.is_available() else 'cpu'
)

def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)

INSTANCES = {}


#extract features from images
# feats = extractor([
#     'testingMedia/saddoumi1.png',
#     'testingMedia/saddoumi2.png',
#     'testingMedia/saddoumi3.png'
# ])
def main():
    # use video source and yolo model instantiation
    video_source = "../testingMedia/saddam.mp4"
    yolo_model = YOLO(YOLO_PATH)
    # for a webcam, just do 0 instead of video path.
    cap = cv2.VideoCapture(0)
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
                    
                    confidence = float(box.conf[0])
                    
                    
                    # Draw the rectangle on the frame
                    
                    cropped_person = frame[y1:y2, x1:x2]
                    if cropped_person.size <= 0:
                        continue
                    feat = EXTRACTOR([cropped_person])
                    Z = l2n(np.array(feat))
                    found_similar = False
                    highest_sim = 0
                    correct_key, correct_value = None, None
                    for key, value in INSTANCES.items():
                        sims = (Z @ value[0].T).ravel()
                        if (sims > 0.6):
                            if (sims > highest_sim):
                                highest_sim = sims
                                found_similar = True
                                correct_key = key
                                correct_value = value
                            #average our feature detection
                    if found_similar == False:
                        b = np.random.randint(0, 256)
                        g = np.random.randint(0, 256)
                        r = np.random.randint(0, 256)

                        random_color = (int(b), int(g), int(r))
                        INSTANCES[len(INSTANCES)] = [Z, random_color]
                        cv2.rectangle(frame, (x1, y1), (x2, y2), random_color, 2)
                        label = f"Instance {len(INSTANCES)}: {confidence:.2f}"
                        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, random_color, 2)
                    else:
                        (INSTANCES[correct_key])[0] += Z
                        (INSTANCES[correct_key])[0]/=2
                        cv2.rectangle(frame, (x1, y1), (x2, y2), correct_value[1], 2)
                        label = f"Instance {key}: {confidence:.2f}"
                        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, correct_value[1], 2)
                        found_similar = False
  
                    # Put the label text above the rectangle
                    
        out.write(frame)
        
        
    cap.release()
    out.release()
    cv2.destroyAllWindows()
        
if __name__ == "__main__":
    main()