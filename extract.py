import cv2, os
os.makedirs('frames', exist_ok=True)
cap = cv2.VideoCapture('videoplayback.mp4')
i = 0
while i < 30:
    ret, frame = cap.read()
    if not ret: break
    cv2.imwrite(f'frames/frame_{i:04d}.png', frame)
    i += 1
cap.release()
print(f'Extracted {i} frames')