# pc_send_hands_optimized.py
import cv2, serial, numpy as np
import mediapipe as mp
import random

WIDTH, HEIGHT = 32, 8
SERIAL_PORT = "/dev/tty.usbmodem2101"
BAUD = 115200

# Initial random sand blocks
sand_blocks = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
# Pre-populate 20 blocks at random positions
for _ in range(20):
    x = random.randint(0, WIDTH - 1)
    y = random.randint(0, HEIGHT - 1)
    sand_blocks[y, x] = 1  # 1 = sand

# using arduino or not
arduino_connected = False
if arduino_connected:
    ser = serial.Serial(SERIAL_PORT, BAUD, timeout=1)
else:
    ser = None
import time

time.sleep(2)  # Arduino reset

cap = cv2.VideoCapture(0)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.5)

# precompute scale factors once
_, frame = cap.read()
cam_h, cam_w = frame.shape[:2]
led_ratio = WIDTH / HEIGHT
cam_ratio = cam_w / cam_h
if cam_ratio > led_ratio:
    new_w = int(cam_h * led_ratio)
    x_offset, y_offset = (cam_w - new_w) // 2, 0
    scale_x, scale_y = WIDTH / new_w, HEIGHT / cam_h
else:
    new_h = int(cam_w / led_ratio)
    x_offset, y_offset = 0, (cam_h - new_h) // 2
    scale_x, scale_y = WIDTH / cam_w, HEIGHT / new_h

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)

        # hands detection
        results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        # black LED matrix
        hand_mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        if results.multi_hand_landmarks:
            for hand in results.multi_hand_landmarks:
                for lm in hand.landmark:
                    x_px = int((lm.x * cam_w - x_offset) * scale_x)
                    y_px = int((lm.y * cam_h - y_offset) * scale_y)
                    if 0 <= x_px < WIDTH and 0 <= y_px < HEIGHT:
                        hand_mask[y_px, x_px] = 255

        new_sand_blocks = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        # Update sand blocks
        for y in range(HEIGHT):
            for x in range(WIDTH):
                if sand_blocks[y, x] == 1:
                    ny = y
                    # Try to fall down if empty
                    if (
                        y < HEIGHT - 1
                        and hand_mask[y + 1, x] == 0
                        and sand_blocks[y + 1, x] == 0
                    ):
                        ny += 1
                    else:
                        # Slide left/right if blocked
                        moved = False
                        for dx in [-1, 1]:
                            nx = x + dx
                            if (
                                0 <= nx < WIDTH
                                and y < HEIGHT - 1
                                and hand_mask[y + 1, nx] == 0
                                and sand_blocks[y + 1, nx] == 0
                            ):
                                new_sand_blocks[y + 1, nx] = 1
                                moved = True
                                break
                        if moved:
                            continue
                    # Update new position
                    new_sand_blocks[ny, x] = 1
        sand_blocks = new_sand_blocks

        # pack bits efficiently (1 = sand OR hand)
        pixels = bytearray()
        for y in range(HEIGHT):
            byte = 0
            for x in range(WIDTH):
                val = (hand_mask[y, x] > 127) or (sand_blocks[y, x] == 1)
                byte = (byte << 1) | val
                if x % 8 == 7:
                    pixels.append(byte)
                    byte = 0
            if WIDTH % 8 != 0:
                byte <<= 8 - (WIDTH % 8)
                pixels.append(byte)
        if arduino_connected:
            ser.write(bytearray([0xAA, 0x55]) + pixels)

        # visualize: sand=green, hand=white
        vis = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        vis[hand_mask > 0] = (255, 255, 255)
        vis[sand_blocks == 1] = (0, 255, 0)
        vis = cv2.resize(
            vis, (WIDTH * 50, HEIGHT * 50), interpolation=cv2.INTER_NEAREST
        )
        cv2.imshow("Sand + Hand", vis)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    if arduino_connected:
        ser.close()
    cv2.destroyAllWindows()
