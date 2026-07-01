import cv2
import threading
import time

frame_received = False

def run_capture(cap):
    global frame_received
    print("Background thread: starting read loop...")
    for _ in range(10):
        ret, frame = cap.read()
        if ret and frame is not None:
            print(f"Background thread success! Frame shape: {frame.shape}")
            frame_received = True
            break
        else:
            print(f"Background thread failed: success={ret}")
        time.sleep(0.1)

def test_thread_capture():
    print("Main thread: opening camera...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Failed to open camera on main thread")
        return
        
    t = threading.Thread(target=run_capture, args=(cap,))
    t.start()
    t.join()
    
    cap.release()
    print(f"Test finished. Frame received on background thread? {frame_received}")

if __name__ == '__main__':
    test_thread_capture()
