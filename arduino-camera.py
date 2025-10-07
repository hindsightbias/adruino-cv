# pc_send_center.py
import cv2, serial, time, numpy as np

WIDTH = 32
HEIGHT = 8
SERIAL_PORT = "/dev/tty.usbmodem101"  # <-- change this
BAUD = 115200

ser = serial.Serial(SERIAL_PORT, BAUD, timeout=1)
time.sleep(2)  # wait for Arduino to reset

cap = cv2.VideoCapture(0)
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)  # mirror horizontally

        # crop center region to LED aspect ratio
        cam_h, cam_w, _ = frame.shape
        led_ratio = WIDTH / HEIGHT
        cam_ratio = cam_w / cam_h

        if cam_ratio > led_ratio:
            # crop width
            new_w = int(cam_h * led_ratio)
            offset = (cam_w - new_w) // 2
            crop = frame[:, offset : offset + new_w]
        else:
            # crop height
            new_h = int(cam_w / led_ratio)
            offset = (cam_h - new_h) // 2
            crop = frame[offset : offset + new_h, :]

        # resize cropped area to 32x8
        crop_small = cv2.resize(crop, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)

        # convert to grayscale and threshold to black/white
        gray = cv2.cvtColor(crop_small, cv2.COLOR_BGR2GRAY)
        _, bw = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

        # send black/white to Arduino
        pixels = bytearray()
        for y in range(HEIGHT):
            byte = 0
            for x in range(WIDTH):
                val = 1 if bw[y, x] > 127 else 0
                byte = (byte << 1) | val
                if x % 8 == 7:  # every 8 LEDs, append
                    pixels.append(byte)
                    byte = 0
            # append remaining bits if WIDTH not multiple of 8
            if WIDTH % 8 != 0:
                byte <<= 8 - (WIDTH % 8)
                pixels.append(byte)

        # send RGB to Arduino
        # pixels = bytearray()
        # for y in range(HEIGHT):
        #     for x in range(WIDTH):
        #         b, g, r = crop_small[y, x]  # OpenCV is BGR
        #         pixels.extend([r, g, b])
        packet = bytearray([0xAA, 0x55]) + pixels
        ser.write(packet)

        # preview window
        # cv2.imshow(
        #     "preview",
        #     cv2.resize(
        #         crop_small, (WIDTH * 20, HEIGHT * 20), interpolation=cv2.INTER_NEAREST
        #     ),
        # )

        # overlay x,y coordinates
        preview = cv2.resize(
            crop_small, (WIDTH * 50, HEIGHT * 50), interpolation=cv2.INTER_NEAREST
        )
        for y in range(HEIGHT):
            for x in range(WIDTH):
                cell_x = x * 50 + 2
                cell_y = y * 50 + 35
                cv2.putText(
                    preview,
                    f"{x},{y}",
                    (cell_x, cell_y),
                    cv2.FONT_HERSHEY_PLAIN,
                    1,
                    (0, 255, 0),
                    1,
                )

        # show preview
        cv2.imshow("preview", preview)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        time.sleep(0.03)  # throttle ~30ms
finally:
    cap.release()
    ser.close()
    cv2.destroyAllWindows()
