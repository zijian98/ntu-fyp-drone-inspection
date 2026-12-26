import time
from djitellopy import tello
from cv2 import cv2
import numpy as np
from natsort import natsorted
from operator import itemgetter


def PID(kp, ki, kd, target, ref, dt, prev_output, prev_error):

    error = target - ref
    output = prev_output + kp*(error - prev_error) + ki*error*dt + kd*(error - prev_error) / dt

    return [output, error]


# Define parameters
bbox_dim = []

prev_roll = 0
prev_roll_error = 0

prev_altitude = 0
prev_altitude_error = 0

prev_pitch = 0
prev_pitch_error = 0

delta_t = 0.001
checkpoint = 0
duration = 0
no_bbox = True
initial = True

# Loading object detection SSD Mobilenet model
config_file = '../models/mobilenet_SSD/ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt'
frozen_model = '../models/mobilenet_SSD/frozen_inference_graph.pb'

model = cv2.dnn_DetectionModel(frozen_model, config_file)

model.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)  # Use GPU
model.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)  # Use GPU

class_labels = []
file_name = './models/mobilenet_SSD/Labels.txt'
with open(file_name, 'rt') as fpt:
    classLabels = fpt.read().rstrip('\n').split('\n')

model.setInputSize(720, 720)
model.setInputScale(1.0 / 255)
model.setInputMean((127.5, 127.5, 127.5))
model.setInputSwapRB(True)

# set font
font_scale = 3
font = cv2.FONT_HERSHEY_PLAIN

# Connecting to drone
drone = tello.Tello()
drone.connect()
# drone.takeoff()
# drone.land()
drone.streamon()
tello_cam = drone.get_frame_read()

# Drone operation
while True:
    start_time = time.time()
    frame = tello_cam.frame
    video_H, video_W, layers = frame.shape
    frame_area = video_W * video_H
    frame_center_x = video_W / 2
    frame_center_y = video_H / 2
    if (duration - start_time) > 0:
        cv2.putText(frame, "Drone stable!", (10, 40), font, fontScale=2, color=(0, 255, 0), thickness=2)

    iou_color = (255, 255, 0)  # Cyan color
    iou_box = cv2.rectangle(frame, (200, 200), (700, 500), iou_color, thickness=1)
    iou_length = 300
    iou_breadth = 300
    iou_area = iou_length * iou_breadth

    if initial:  # After taking off
        drone.send_rc_control(0, 0, 15, 0)

    ClassIndex, confidence, bbox = model.detect(frame, confThreshold=0.55)

    if len(ClassIndex) != 0:
        for ClassInd, conf, boxes in zip(ClassIndex.flatten(), confidence.flatten(), bbox):
            #  Show ONLY bicycle class
            if ClassInd == 2:
                initial = False
                bbox_x = boxes[2]  # Width of bbox
                bbox_y = boxes[3]  # Height of bbox
                bbox_center_x = boxes[0] + bbox_x / 2  # Top left x corner + width / 2
                bbox_center_y = boxes[1] + bbox_y / 2  # Top left y corner + height / 2
                bbox_area = bbox_x * bbox_y  # Width * Height

                bbox_dim.append([boxes, bbox_center_x, bbox_center_y, bbox_area])  # Store all details of every box
                natsorted(bbox_dim, key=itemgetter(2))  # Sort in ascending order by area

    # Check for any detected bicycle
    if len(bbox_dim) != 0 and (duration - start_time) <= 0 and not initial:
        no_bbox = False
        bbox_biggest = bbox_dim[-1]

        # Drawing lines on the frame
        cv2.rectangle(frame, bbox_biggest[0], (255, 0, 0), 2)
        cv2.putText(frame, classLabels[1],
                    (bbox_biggest[0][0] + 10, bbox_biggest[0][1] + 40), font,
                    fontScale=font_scale, color=(0, 255, 0), thickness=3)
        cv2.circle(frame, (int(bbox_biggest[1]), int(bbox_biggest[2])), 5, (0, 0, 255), -1)
        cv2.line(frame, (int(video_W / 2), int(video_H / 2)), (int(bbox_biggest[1]), int(bbox_biggest[2])),
                 (0, 255, 0), 2)

        # Flight Control algorithm
        roll = PID(kp=0.5, ki=0.03, kd=0.0,
                   target=bbox_biggest[1],
                   ref=frame_center_x,
                   dt=delta_t,
                   prev_output=prev_roll,
                   prev_error=prev_roll_error)

        prev_roll = roll[0]
        prev_roll_error = roll[1]
        roll = int(np.clip(roll[0], -10, 10))  # Velocity limit for roll

        altitude = PID(kp=0.5, ki=0.03, kd=0.0,
                       target=bbox_biggest[2],
                       ref=frame_center_y,
                       dt=delta_t,
                       prev_output=prev_altitude,
                       prev_error=prev_altitude_error)

        prev_altitude = altitude[0]
        prev_altitude_error = altitude[1]
        altitude = int(np.clip(altitude[0], -20, 20))  # Velocity limit for altitude

        pitch = PID(kp=0.5/1000, ki=0.03/1000, kd=0.0/1000,
                    target=bbox_biggest[3],
                    ref=0.2 * iou_area,
                    dt=delta_t,
                    prev_output=prev_pitch,
                    prev_error=prev_pitch_error)

        prev_pitch = pitch[0]
        prev_pitch_error = pitch[1]
        pitch = int(np.clip(pitch[0], -15, 15))  # Velocity limit for pitch

        #  First target reached
        if checkpoint == 0 and not no_bbox:
            drone.send_rc_control(roll, -pitch, -altitude, 0)
            #  Stop drone when slow enough
            if pitch in range(-10, 10) and roll in range(-5, 5) and altitude in range(-5, 5):
                checkpoint = 1
                bbox_dim = []
                drone.send_rc_control(0, 0, 0, 0)
                duration = time.time() + 10  # Get current time of alignment + 10 seconds (countdown)
                no_bbox = True

        #  Second target reached
        if checkpoint == 1 and not no_bbox and bbox_biggest[1] in range(200, 500):
            drone.send_rc_control(roll, -pitch, -altitude, 0)
            #  Stop drone when slow enough
            if pitch in range(-10, 10) and roll in range(-5, 5) and altitude in range(-5, 5):
                checkpoint = 2
                bbox_dim = []
                drone.send_rc_control(0, 0, 0, 0)
                duration = time.time() + 10  # Get current time of alignment + 10 seconds (countdown)
                no_bbox = True

        #  Last target reached
        if checkpoint == 2 and not no_bbox and bbox_biggest[1] in range(200, 500):
            drone.send_rc_control(roll, -pitch, -altitude, 0)
            #  Stop drone when slow enough
            if pitch in range(-10, 10) and roll in range(-5, 5) and altitude in range(-5, 5):
                checkpoint = 3
                bbox_dim = []
                drone.send_rc_control(0, 0, 0, 0)
                duration = time.time() + 3  # Get current time of alignment + 3 seconds (countdown)
                no_bbox = True

    cv2.imshow('Detected objects', frame)

    # Drone always move left when there are no detected objects
    if not initial and no_bbox and (duration - start_time) <= 5:
        bbox_dim = []
        drone.send_rc_control(-15, 0, 0, 0)

    end_time = time.time()
    delta_t = end_time - start_time  # Time taken to complete this iteration

    if cv2.waitKey(1) & 0xFF == ord('q'):  # Press Q to stop video stream and land drone
        drone.streamoff()
        drone.land()
        break

cv2.destroyAllWindows()

