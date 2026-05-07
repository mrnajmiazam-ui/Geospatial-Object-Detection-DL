from ultralytics import YOLO
import os

def train_geospatial_model():
    # 1. Load the model. 'yolov8n.pt' is the smallest and fastest.
    # It’s great for a baseline because it trains quickly.
    model = YOLO('yolov8n.pt')

    # 2. Start training
    # - data: the path to your yaml file
    # - epochs: how many times the model sees the whole dataset (start with 50)
    # - imgsz: typical satellite image resolution is 640
    # - device: use 0 for GPU (if you have one) or 'cpu'
    results = model.train(
        data='data.yaml', 
        epochs=50, 
        imgsz=640, 
        batch=4,
        workers=0,  # Set to 0 for Windows to avoid multiprocessing issues
        name='geospatial_baseline',
        device='0'  # Change to 0 if you have an NVIDIA GPU
    )

    print("Training Complete! Model saved in runs/detect/geospatial_baseline/weights/best.pt")

if __name__ == "__main__":
    train_geospatial_model()