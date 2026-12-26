import os
import cv2
import djitellopy
import keyboard as kb


def get_keyboard():  # Keyboard
    lr, fb, ud, yv = 0, 0, 0, 0

    speed = 50

    if kb.is_pressed("a"):
        lr = speed
    elif kb.is_pressed("d"):
        lr = -speed

    if kb.is_pressed("w"):
        fb = speed
    elif kb.is_pressed("s"):
        fb = -speed

    if kb.is_pressed("c"):
        ud = speed
    elif kb.is_pressed("v"):
        ud = -speed

    if kb.is_pressed("e"):
        yv = 100
    elif kb.is_pressed("r"):
        yv = -100

    return [-lr, fb, ud, yv]

drone = djitellopy.Tello()
drone.connect()
drone.streamon()
drone.takeoff()
tello_cam = drone.get_frame_read()

while True:
    frame = tello_cam.frame
    vel = get_keyboard()
    drone.send_rc_control(vel[0], vel[1], vel[2], vel[3])

    cv2.imshow("FPV", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        drone.land()
        break

drone.streamoff()
