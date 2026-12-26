import os
from cv2 import cv2
import djitellopy
import keyboard as kb
import controller


def get_keyboard():  # Keyboard
    lr, fb, ud, yv = 0, 0, 0, 0

    speed = 20

    if kb.is_pressed("a"):
        lr = speed
    elif kb.is_pressed("d"):
        lr = -speed

    if kb.is_pressed("w"):
        fb = speed
    elif kb.is_pressed("s"):
        fb = -speed

    if kb.is_pressed("z"):
        ud = speed
    elif kb.is_pressed("x"):
        ud = -speed

    if kb.is_pressed("q"):
        lr = speed
    elif kb.is_pressed("e"):
        lr = -speed

    return [-lr, fb, ud, yv]


def get_analog_value():  # Controller
    speed = 0
    left_x = joystick.get_axis(0)  # Roll left / right
    left_y = joystick.get_axis(1)  # Pitch forward / backward
    right_x = joystick.get_axis(2)  # Yaw left / right
    up = joystick.get_button(0)  # Ascend
    down = joystick.get_button(1)  # Descend

    if up:
        speed = 15
    elif down:
        speed = -15

    return [int(left_x * 20), -int(left_y * 20), speed, int(right_x * 50)]


joystick = controller.init_controller()
drone = djitellopy.Tello()
drone.connect()
drone.streamon()
drone.takeoff()
tello_cam = drone.get_frame_read()

count = 0
folder_name = 'drone_straight_right'
os.makedirs(folder_name)

cmd_data = open(os.path.join(folder_name, 'controller_cmd.txt'), 'w')

while True:
    frame = tello_cam.frame
    if joystick is None:
        vel = get_keyboard()
    else:
        vel = get_analog_value()

    drone.send_rc_control(vel[0], vel[1], vel[2], vel[3])

    cv2.imshow("FPV", frame)

    frame_path = os.path.join(folder_name, f'drone_straight_right{count}.jpg')
    cv2.imwrite(frame_path, frame)
    cmd_data.write(frame_path + ' ' + str(' '.join(map(str, vel))) + '\n')

    if cv2.waitKey(1) & 0xFF == ord('q'):
        cmd_data.close()
        drone.land()
        break

drone.streamoff()
