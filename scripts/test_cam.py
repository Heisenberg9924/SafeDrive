import cv2

for idx in [0, 1]:
    print(f"\nTesting /dev/video{idx}")

    cap = cv2.VideoCapture(idx)

    print("Opened:", cap.isOpened())

    ret, frame = cap.read()

    print("Read:", ret)

    if ret:
        print(frame.shape)

    cap.release()