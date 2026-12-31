
import cv2
import numpy as np


def get_color_name(bgr):

    pixel = np.array([[bgr]], dtype=np.uint8)

    hsv = cv2.cvtColor(
        pixel, cv2.COLOR_BGR2HSV
    )

    h, s, v = map(int, hsv[0][0])

    # Black
    if v < 35:
        return "black"

    # Neutral colours
    if s < 30:
        if v >= 200:
            return "white"

        return "grey"

    # Cream and beige
    if 10 <= h < 35 and s < 80:
        if v >= 190:
            return "cream"

        if v >= 120:
            return "beige"

    # Brown: darker orange shades
    if 5 <= h < 20 and v < 155:
        return "brown"

    # Red and light pink
    if h < 10 or h >= 170:

        if s < 130 and v > 180:
            return "pink"

        return "red"

    if h < 22:
        return "orange"

    if h < 32:
        return "yellow"

    if h < 85:
        return "green"

    if h < 100:
        return "cyan"

    if h < 130:
        return "blue"

    if h < 150:
        return "purple"

    return "pink"
