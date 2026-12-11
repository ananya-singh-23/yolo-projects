from ultralytics import YOLO
import cv2
model=YOLO("../yolo-weights/yolov8l.pt")
results=model("images/3.png",show=True)

annotated_frame= results[0].plot()
cv2.imshow("yolo",annotated_frame)

cv2.waitKey(0)
