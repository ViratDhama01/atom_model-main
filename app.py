import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import asyncio
import websockets
import json
import math
import os
import time

# --- CONFIG ---
SENSITIVITY = 0.7  # High sensitivity for instant response
PORT = 8765
MODEL_PATH = 'hand_landmarker.task'

# Check if model exists
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file {MODEL_PATH} not found. Please download it.")

# Initialize MediaPipe Tasks HandLandmarker
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(base_options=base_options,
                                       running_mode=vision.RunningMode.VIDEO,
                                       num_hands=2,
                                       min_hand_detection_confidence=0.5,
                                       min_hand_presence_confidence=0.5,
                                       min_tracking_confidence=0.5)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
clients = set()

# State for smoothing
curr_x, curr_y, curr_p = 0.5, 0.5, 0.1
curr_rx, curr_ry, curr_rz = 0, 0, 0

async def ws_handler(ws):
    print(f"New client connected! Total: {len(clients)+1}")
    clients.add(ws)
    try: await ws.wait_closed()
    finally: clients.remove(ws)

async def tracker():
    global curr_x, curr_y, curr_p, curr_rx, curr_ry, curr_rz
    
    print("Tracker started...")
    start_time = time.time()
    
    while True:
        ret, frame = cap.read()
        if not ret: 
            print("Failed to read frame")
            await asyncio.sleep(0.01)
            continue
        
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Calculate timestamp in ms
        timestamp_ms = int((time.time() - start_time) * 1000)
        
        # Convert to MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        
        # Detect
        try:
            result = detector.detect_for_video(mp_image, timestamp_ms)
        except Exception as e:
            print(f"Detection error: {e}")
            await asyncio.sleep(0.01)
            continue

        if result.hand_landmarks:
            print(f"Hands detected: {len(result.hand_landmarks)}") # DEBUG
            hands_list = result.hand_landmarks
            count = len(hands_list)
            
            # --- COMBINED STATE VARIABLES ---
            final_x, final_y = 0.5, 0.5
            final_pinch = 0.0
            final_rx, final_ry, final_rz = 0.0, 0.0, 0.0

            if count == 1:
                # SINGLE HAND LOGIC
                lm = hands_list[0] # List of NormalizedLandmark
                final_x, final_y = lm[9].x, lm[9].y
                
                # Pinch (Size) - Distance between Thym (4) and Index (8)
                final_pinch = math.hypot(lm[8].x - lm[4].x, lm[8].y - lm[4].y) * 2 # Scale up a bit

                # Rotation (Same as before)
                final_rx = (lm[0].z - lm[9].z) * 15
                final_ry = (lm[5].z - lm[17].z) * 15 
                final_rz = math.atan2(lm[9].y - lm[0].y, lm[9].x - lm[0].x) + (math.pi/2)

            elif count == 2:
                # DUAL HAND LOGIC
                lm1 = hands_list[0]
                lm2 = hands_list[1]

                # 1. POSITION: Midpoint between two hands (using Wrist or Middle Finger MCP)
                h1_x, h1_y = lm1[9].x, lm1[9].y
                h2_x, h2_y = lm2[9].x, lm2[9].y
                final_x = (h1_x + h2_x) / 2
                final_y = (h1_y + h2_y) / 2

                # 2. PINCH (ZOOM): Distance between the two hands
                # We simply measure dist between the two middle attributes
                dist_hands = math.hypot(h1_x - h2_x, h1_y - h2_y)
                # Map logic: 0.1 (close) -> 0.0 pinch, 0.8 (far) -> 1.0+ pinch
                final_pinch = (dist_hands - 0.1) 

                # 3. ROTATION: Use Primary Hand (usually the first detected or right hand)
                # We'll just take the first one for simplicity, or average
                # Avering rotation vectors is tricky, let's just use hand 0 for rotation control
                final_rx = (lm1[0].z - lm1[9].z) * 15
                final_ry = (lm1[5].z - lm1[17].z) * 15 
                final_rz = math.atan2(lm1[9].y - lm1[0].y, lm1[9].x - lm1[0].x) + (math.pi/2)

            # --- SMOOTHING ---
            curr_x += (final_x - curr_x) * SENSITIVITY
            curr_y += (final_y - curr_y) * SENSITIVITY
            curr_p += (final_pinch - curr_p) * SENSITIVITY
            
            curr_rx += (final_rx - curr_rx) * SENSITIVITY
            curr_ry += (final_ry - curr_ry) * SENSITIVITY
            curr_rz += (final_rz - curr_rz) * SENSITIVITY
            
            data = {
                "x": round(curr_x, 3),
                "y": round(curr_y, 3),
                "pinch": round(curr_p, 4),
                "rx": round(curr_rx, 3),
                "ry": round(curr_ry, 3),
                "rz": round(curr_rz, 3),
                "hands": count
            }

            if clients:
                msg = json.dumps(data)
                await asyncio.gather(*[c.send(msg) for c in clients])
        else:
             # print("No hands detected") # DEBUG
             pass

        await asyncio.sleep(0.01)

async def main():
    print(f"Server started on ws://localhost:{PORT}")
    async with websockets.serve(ws_handler, "localhost", PORT):
        await tracker()

if __name__ == "__main__":
    asyncio.run(main())