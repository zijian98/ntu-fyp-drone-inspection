import pygame


def init_controller():
    pygame.init()
    num_joysticks = pygame.joystick.get_count()
    if num_joysticks == 0:
        print("No joysticks attached! Using keyboard!")
        return None

    joystick = pygame.joystick.Joystick(0)
    joystick.init()
    j_id = joystick.get_id()
    j_name = joystick.get_name()
    num_axes = joystick.get_numaxes()

    print(j_id, j_name)
    print('Number of axes: ' + str(num_axes))

    return joystick


