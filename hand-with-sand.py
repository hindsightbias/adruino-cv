# interactive_sand_hand_2bit.py
import cv2, serial, numpy as np, time, random
import mediapipe as mp

WIDTH, HEIGHT = 32, 8
SERIAL_PORT = "/dev/tty.usbmodem2101"  # update if needed
BAUD = 115200

# using arduino or not
arduino_connected = False
if arduino_connected:
    ser = serial.Serial(SERIAL_PORT, BAUD, timeout=1)
else:
    ser = None
time.sleep(2)

cap = cv2.VideoCapture(0)
mp_hands = mp.solutions.hands
hands_detector = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.5)

# sand grid (20 blocks total)
sand_blocks = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
count = 0
while count < 20:
    x, y = random.randint(0, WIDTH - 1), random.randint(0, HEIGHT - 1)
    if sand_blocks[y, x] == 0:
        sand_blocks[y, x] = 1
        count += 1

# precompute scaling factors
ret, frame = cap.read()
if not ret:
    raise RuntimeError("Camera error.")
cam_h, cam_w = frame.shape[:2]
led_ratio, cam_ratio = WIDTH / HEIGHT, cam_w / cam_h
if cam_ratio > led_ratio:
    new_w = int(cam_h * led_ratio)
    x_offset, y_offset = (cam_w - new_w) // 2, 0
    scale_x, scale_y = WIDTH / new_w, HEIGHT / cam_h
else:
    new_h = int(cam_w / led_ratio)
    x_offset, y_offset = 0, (cam_h - new_h) // 2
    scale_x, scale_y = WIDTH / cam_w, HEIGHT / new_h

prev_centroid = None


def pack_and_send_2bit(sand, hand):
    """Pack LEDs with 2 bits each (00=empty, 01=hand, 10=sand)."""
    pixels = bytearray()
    for y in range(HEIGHT):
        byte = 0
        bits = 0
        for x in range(WIDTH):
            val = 0b00
            if sand[y, x]:
                val = 0b10
            elif hand[y, x] > 127:
                val = 0b01
            byte = (byte << 2) | val
            bits += 2
            if bits == 8:
                pixels.append(byte)
                byte = 0
                bits = 0
        if bits > 0:  # pad leftover bits
            byte <<= 8 - bits
            pixels.append(byte)
    if arduino_connected:
        ser.write(bytearray([0xAA, 0x55]) + pixels)


try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)

        results = hands_detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        hand_mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        points = []

        if results.multi_hand_landmarks:
            for hand in results.multi_hand_landmarks:
                for lm in hand.landmark:
                    x_led = int((lm.x * cam_w - x_offset) * scale_x)
                    y_led = int((lm.y * cam_h - y_offset) * scale_y)
                    if 0 <= x_led < WIDTH and 0 <= y_led < HEIGHT:
                        hand_mask[y_led, x_led] = 255
                        points.append((x_led, y_led))

        if points:
            cx, cy = np.mean([p[0] for p in points]), np.mean([p[1] for p in points])
            dx = dy = 0
            if prev_centroid:
                dx, dy = cx - prev_centroid[0], cy - prev_centroid[1]
            prev_centroid = (cx, cy)
        else:
            dx = dy = 0
            prev_centroid = None

        sx, sy = int(np.sign(dx)), int(np.sign(dy))
        new_sand = np.zeros_like(sand_blocks)

        for y in range(HEIGHT - 1, -1, -1):
            for x in range(WIDTH):
                if sand_blocks[y, x] != 1:
                    continue
                if hand_mask[y, x] == 0:
                    if (
                        y < HEIGHT - 1
                        and hand_mask[y + 1, x] == 0
                        and sand_blocks[y + 1, x] == 0
                    ):
                        new_sand[y + 1, x] = 1
                    else:
                        new_sand[y, x] = 1
                else:
                    if sy == -1:  # hand moving up
                        col = np.where(hand_mask[:, x] > 0)[0]
                        if col.size:
                            top = col.min()
                            for ty in range(top - 1, -1, -1):
                                if hand_mask[ty, x] == 0 and sand_blocks[ty, x] == 0:
                                    new_sand[ty, x] = 1
                                    break
                            else:
                                new_sand[y, x] = 1
                        else:
                            new_sand[y, x] = 1
                    elif sx != 0:  # hand moving sideways
                        nx = x + sx
                        if (
                            0 <= nx < WIDTH
                            and sand_blocks[y, nx] == 0
                            and hand_mask[y, nx] == 0
                        ):
                            new_sand[y, nx] = 1
                        else:
                            new_sand[y, x] = 1
                    else:
                        new_sand[y, x] = 1

        sand_blocks = new_sand
        pack_and_send_2bit(sand_blocks, hand_mask)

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
