import cv2

def test_cameras():
    print("=== Testing Camera Accessibility ===")
    for index in range(4):
        print(f"Testing camera index {index}...")
        cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            print(f"  Camera {index} could NOT be opened.")
            continue
        
        # Try to read a frame
        ret, frame = cap.read()
        if ret and frame is not None:
            print(f"  [SUCCESS] Camera {index} opened and successfully read a frame of shape {frame.shape}!")
        else:
            print(f"  [WARNING] Camera {index} opened but failed to read frame (success={ret}).")
        cap.release()

if __name__ == '__main__':
    test_cameras()
