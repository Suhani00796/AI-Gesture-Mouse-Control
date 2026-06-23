import cv2
import pyautogui
import time
import os
import urllib.request
import mediapipe as mp

# Remap PyAutoGUI delays to make actions completely instantaneous
pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True  

# Modern MediaPipe Setup
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

MODEL_FILE = "hand_landmarker.task"

if not os.path.exists(MODEL_FILE):
    print("Downloading hand model... please wait...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, MODEL_FILE)
    print("Download complete!")

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_FILE),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)

prev_index_y = None
prev_middle_x, prev_middle_y = None, None
ring_was_down = True  

cap = cv2.VideoCapture(0)

# --- STABILIZATION CONFIGURATION ---
MOUSE_SENSITIVITY = 2.4
SMOOTHING_FACTOR = 0.20  # Lowered slightly for even better stabilization
DEADZONE_PIXELS = 2      
smooth_dx, smooth_dy = 0.0, 0.0

with HandLandmarker.create_from_options(options) as landmarker:
    print("Camera running... Press 'q' on the window to exit.")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        timestamp_ms = int(time.time() * 1000)
        results = landmarker.detect_for_video(mp_image, timestamp_ms)

        if results.hand_landmarks:
            for hand_landmarks in results.hand_landmarks:
                # Get landmarks for complete structural tracking (Tip, PIP joint, MCP joint/Knuckle)
                index_tip, index_pip, index_mcp = hand_landmarks[8], hand_landmarks[6], hand_landmarks[5]
                middle_tip, middle_pip, middle_mcp = hand_landmarks[12], hand_landmarks[10], hand_landmarks[9]
                ring_tip, ring_pip, ring_mcp = hand_landmarks[16], hand_landmarks[14], hand_landmarks[13]
                
                # Strict multi-joint extension tracking to eliminate errors
                index_up = (index_tip.y < index_pip.y) and (index_pip.y < index_mcp.y)
                middle_up = (middle_tip.y < middle_pip.y) and (middle_pip.y < middle_mcp.y)
                ring_up = (ring_tip.y < ring_pip.y) and (ring_pip.y < ring_mcp.y)

                # RULE 1: INDEX FINGER ONLY -> SCROLLING
                if index_up and not middle_up and not ring_up:
                    prev_middle_x, prev_middle_y = None, None  
                    smooth_dx, smooth_dy = 0.0, 0.0
                    ring_was_down = True
                    
                    cx, cy = int(index_tip.x * w), int(index_tip.y * h)
                    cv2.circle(frame, (cx, cy), 15, (0, 255, 0), -1)
                    cv2.putText(frame, "SCROLL", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                    if prev_index_y is not None:
                        if index_tip.y < prev_index_y - 0.002:
                            pyautogui.scroll(50)
                        elif index_tip.y > prev_index_y + 0.002:
                            pyautogui.scroll(-50)
                    prev_index_y = index_tip.y

                # RULE 2: MIDDLE FINGER ONLY -> MOVE CURSOR
                elif middle_up and not index_up and not ring_up:
                    prev_index_y = None 
                    ring_was_down = True
                    
                    cx, cy = int(middle_tip.x * w), int(middle_tip.y * h)
                    cv2.circle(frame, (cx, cy), 15, (255, 0, 0), -1)
                    cv2.putText(frame, "MOVE MOUSE", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

                    screen_w, screen_h = pyautogui.size()
                    current_x, current_y = int(middle_tip.x * screen_w), int(middle_tip.y * screen_h)

                    if prev_middle_x is not None and prev_middle_y is not None:
                        raw_dx = (current_x - prev_middle_x) * MOUSE_SENSITIVITY
                        raw_dy = (current_y - prev_middle_y) * MOUSE_SENSITIVITY
                        
                        smooth_dx = (raw_dx * SMOOTHING_FACTOR) + (smooth_dx * (1.0 - SMOOTHING_FACTOR))
                        smooth_dy = (raw_dy * SMOOTHING_FACTOR) + (smooth_dy * (1.0 - SMOOTHING_FACTOR))
                        
                        move_x = int(smooth_dx) if abs(smooth_dx) > DEADZONE_PIXELS else 0
                        move_y = int(smooth_dy) if abs(smooth_dy) > DEADZONE_PIXELS else 0
                        
                        if move_x != 0 or move_y != 0:
                            pyautogui.moveRel(move_x, move_y)

                    prev_middle_x, prev_middle_y = current_x, current_y

                # RULE 3: RING FINGER ONLY -> SELECT / OPEN (LEFT CLICK)
                elif ring_up and not middle_up and not index_up:
                    prev_index_y = None
                    prev_middle_x, prev_middle_y = None, None
                    smooth_dx, smooth_dy = 0.0, 0.0
                    
                    cx, cy = int(ring_tip.x * w), int(ring_tip.y * h)
                    cv2.circle(frame, (cx, cy), 15, (0, 0, 255), -1)
                    cv2.putText(frame, "OPEN / SELECT", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                    if ring_was_down:
                        pyautogui.click(button='left')
                        ring_was_down = False
                
                # RESET STATE IF MULTIPLE FINGERS ARE UP OR HAND IS IDLE
                else:
                    prev_index_y = None
                    prev_middle_x, prev_middle_y = None, None
                    smooth_dx, smooth_dy = 0.0, 0.0
                    if not ring_up:
                        ring_was_down = True
        else:
            prev_index_y = None
            prev_middle_x, prev_middle_y = None, None
            smooth_dx, smooth_dy = 0.0, 0.0
            ring_was_down = True

        cv2.imshow("Hand gesture scrolling", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()