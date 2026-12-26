import time

import djitellopy
from djitellopy import tello
import cv2
import numpy as np
import matplotlib.pyplot as plt

def PID(kp, ki, kd, target, ref, dt, prev_error, integral):
    # ref = current frame center
    # target = detected object center on current frame
    error = ref - target

    integral += error * dt
    derivative = (error - prev_error) / dt

    output = kp * error + ki * integral * dt + kd * derivative
    output = np.clip(output, -15, 15)

    return [output, error, integral]

# Editable parameters
Proportional = 0.36
Integral = 0.103
Derivative = 0.315

config_file = '../models/mobilenet_SSD/ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt'
frozen_model = '../models/mobilenet_SSD/frozen_inference_graph.pb'

# Arrays for storing the graph data
time_array = []
error_altitude_array = []
error_roll_array = []
error_pitch_array = []

# Initialize variables
altitude_integral = 0
prev_altitude = 0
prev_altitude_error = 0

roll_integral = 0
prev_roll = 0
prev_roll_error = 0

pitch_integral = 0
prev_pitch = 0
prev_pitch_error = 0
delta_t = 0.05
initial = True

# Loading object detection SSD Mobilenet model
model = cv2.dnn_DetectionModel(frozen_model, config_file)

# Use GPU
model.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
model.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)

class_labels = []
file_name = '../models/mobilenet_SSD/Labels.txt'
with open(file_name, 'rt') as fpt:
    classLabels = fpt.read().rstrip('\n').split('\n')

model.setInputSize(320, 320)
model.setInputScale(1.0 / 255)
model.setInputMean((127.5, 127.5, 127.5))
model.setInputSwapRB(True)

# set font
font_scale = 3
font = cv2.FONT_HERSHEY_PLAIN

# Connecting to drone
drone = tello.Tello()
drone.connect()
drone.takeoff()
drone.get_battery()
drone.streamon()
tello_cam = drone.get_frame_read()
drone.set_video_fps(djitellopy.Tello.FPS_30)
start_time = time.time()

while True:
    loop_time = time.time()
    frame = tello_cam.frame
    frame = cv2.resize(frame, (320, 320), frame, cv2.INTER_AREA)
    video_H, video_W, layers = frame.shape
    frame_center_x = video_W / 2
    frame_center_y = video_H / 2
    frame_area = video_W * video_H
    target_area = 0.4 * frame_area

    if initial:  # After taking off
        drone.send_rc_control(0, 0, 15, 0)

    ClassIndex, confidence, bbox = model.detect(frame, confThreshold=0.5)

    if len(ClassIndex) != 0:
        for ClassInd, conf, boxes in zip(ClassIndex.flatten(), confidence.flatten(), bbox):
            #  If bicycle class detected
            if ClassInd == 2:
                initial = False # Stop ascending and let PID take over control
                # x1, y1 = top left coordinates of bounding box
                # w, h = Width and Height of bounding box
                x1 = boxes[0]
                y1 = boxes[1]
                w = boxes[2]
                h = boxes[3]
                bbox_area = (x1 + w) * (y1 + h)

                area_ratio = bbox_area / target_area
                # Center of the box
                cx = x1 + w/2
                cy = y1 + h/2
                # Drawing lines on the frame
                cv2.rectangle(frame, boxes, (255, 0, 0), 2)
                cv2.putText(frame, classLabels[1], (x1 + 10, y1 + 40), font,
                            fontScale=font_scale, color=(0, 255, 0), thickness=3)
                # Visualize the drone moving towards the target
                cv2.circle(frame, (int(cx), int(cy)), radius=5, color=(0, 255, 0), thickness=-1)
                cv2.line(frame, (int(frame_center_x), int(frame_center_y)),
                         (int(cx), int(cy)), color=(0, 0, 255), thickness=2)

                # PID Control algorithm
                altitude = PID(kp=Proportional, ki=Integral, kd=Derivative,
                            target=cy,
                            ref=frame_center_y,
                            dt=delta_t,
                            prev_error=prev_altitude_error,
                            integral=altitude_integral)

                roll = PID(kp=Proportional, ki=Integral, kd=Derivative,
                            target=cx,
                            ref=frame_center_x,
                            dt=delta_t,
                            prev_error=prev_roll_error,
                            integral=roll_integral)

                pitch = PID(kp=Proportional, ki=Integral, kd=Derivative,
                            target=100,
                            ref=area_ratio*100,
                            dt=delta_t,
                            prev_error=prev_pitch_error,
                            integral=pitch_integral)

                drone.send_rc_control(-int(roll[0]), -int(pitch[0]), int(altitude[0]), 0)

                prev_altitude, prev_altitude_error = altitude[0], altitude[1]
                prev_roll, prev_roll_error = roll[0], roll[1]
                prev_pitch, prev_pitch_error = pitch[0], pitch[1]
                altitude_integral, roll_integral, pitch_integral = altitude[2], roll[2], pitch[2]

                if time.time() - start_time >= 1:
                    error_altitude_array.append(-prev_altitude_error)
                    error_roll_array.append(prev_roll_error)
                    error_pitch_array.append(prev_pitch_error)
                    time_array.append(time.time() - start_time)

    cv2.imshow('Detected objects', frame)

    end_time = time.time()
    delta_t = end_time - loop_time  # Time taken to complete this iteration

    # Press Q to stop video stream and land drone
    if cv2.waitKey(1) & 0xFF == ord('q'):
        drone.streamoff()
        # drone.land()
        break

cv2.destroyAllWindows()
fig, (ax1, ax2, ax3) = plt.subplots(3, 1)
ax1.plot([], [], 'b-', label='Altitude error')
ax1.legend()
ax1.plot(time_array, error_altitude_array)
ax1.set_ylim(-500, 500)
ax1.axhline(y=0, color='black', linestyle='--')
ax1.set_xlabel('Time (s)')
ax1.set_ylabel('Error (pixels)')

ax2.plot([], [], 'b-', label='Roll error')
ax2.legend()
ax2.plot(time_array, error_roll_array)
ax2.set_ylim(-500, 500)
ax2.axhline(y=0, color='black', linestyle='--')
ax2.set_xlabel('Time (s)')
ax2.set_ylabel('Error (pixels)')

ax3.plot([], [], 'b-', label='Pitch error')
ax3.legend()
ax3.plot(time_array, error_pitch_array)
ax3.set_ylim(-100, 100)
ax3.axhline(y=0, color='black', linestyle='--')
ax3.set_xlabel('Time (s)')
ax3.set_ylabel('Error (pixels ratio)')

fig.suptitle('P: {} | I: {} | D: {}'.format(Proportional, Integral, Derivative))
plt.savefig('./graphs/all_axes_gpu_PID_P{}_I{}_D{}.png'.format(Proportional, Integral, Derivative))
plt.show()
