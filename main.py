import cv2 as cv
import mediapipe as mp
import pyautogui
pyautogui.FAILSAFE = False

mp_hands = mp.solutions.hands

hand = mp_hands.Hands(
    min_detection_confidence=0.75,
    max_num_hands=2
)

cap = cv.VideoCapture(0)

left_x = left_y = None
right_x = right_y = None

# Track which keys are currently held down
pressed_up = False
pressed_left = False
pressed_right = False

while True:
    ret, frame = cap.read()
    if not ret:
        print("video not opened")
        break

    frame = cv.flip(frame, 1)
    h, w = frame.shape[:2]

    result = hand.process(cv.cvtColor(frame, cv.COLOR_BGR2RGB))

    # Reset coordinates each frame
    left_x = left_y = None
    right_x = right_y = None

    if result.multi_hand_landmarks:
        for i, handmark in enumerate(result.multi_hand_landmarks):
            label = result.multi_handedness[i].classification[0].label
            thumb_tip = handmark.landmark[4]

            x_coor = int(thumb_tip.x * w)
            y_coor = int(thumb_tip.y * h)

            cv.circle(frame, (x_coor, y_coor), 5, (0, 255, 0), -1)

            if label == "Left":
                left_x = x_coor
                left_y = y_coor
            elif label == "Right":
                right_x = x_coor
                right_y = y_coor

    # Gesture logic only if both hands detected
    if left_x is not None and right_x is not None:

        cv.line(frame, (left_x, left_y), (right_x, right_y), (0, 255, 0), 2)
        diff = left_y - right_y

        # LEFT
        if diff > 70:
            if not pressed_left:
                pyautogui.keyDown('left')  # hold left
                pressed_left = True
            # Release other keys if held
            if pressed_right:
                pyautogui.keyUp('right')
                pressed_right = False
            if pressed_up:
                pyautogui.keyUp('up')
                pressed_up = False
            cv.putText(frame, "LEFT", (50, 100),
                       cv.FONT_HERSHEY_SIMPLEX, 1,
                       (0, 255, 0), 2, cv.LINE_AA)

        # RIGHT
        elif diff < -70:
            if not pressed_right:
                pyautogui.keyDown('right')  # hold right
                pressed_right = True
            # Release other keys if held
            if pressed_left:
                pyautogui.keyUp('left')
                pressed_left = False
            if pressed_up:
                pyautogui.keyUp('up')
                pressed_up = False
            cv.putText(frame, "RIGHT", (50, 100),
                       cv.FONT_HERSHEY_SIMPLEX, 1,
                       (0, 255, 0), 2, cv.LINE_AA)

        # UP
        else:
            if not pressed_up:
                pyautogui.keyDown('up')  # hold up
                pressed_up = True
            # Release other keys if held
            if pressed_left:
                pyautogui.keyUp('left')
                pressed_left = False
            if pressed_right:
                pyautogui.keyUp('right')
                pressed_right = False
            cv.putText(frame, "UP", (50, 100),
                       cv.FONT_HERSHEY_SIMPLEX, 1,
                       (0, 255, 0), 2, cv.LINE_AA)

    else:
        # If hands lost, release all held keys
        if pressed_left:
            pyautogui.keyUp('left')
            pressed_left = False
        if pressed_right:
            pyautogui.keyUp('right')
            pressed_right = False
        if pressed_up:
            pyautogui.keyUp('up')
            pressed_up = False

    cv.imshow("webcam", frame)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()