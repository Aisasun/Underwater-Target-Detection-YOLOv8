from picamera2 import Picamera2
import time

picam2 = Picamera2()
picam2.start()
time.sleep(2)  # 让相机传感器预热
picam2.capture_file("test.jpg")
picam2.stop()
print("照片已保存为 test.jpg")