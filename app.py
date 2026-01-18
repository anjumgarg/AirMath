import streamlit as st
import cv2
import numpy as np
import mediapipe as mp

# -------------------------
# Streamlit config
# -------------------------
st.set_page_config(page_title="AirMath", layout="wide")
st.title("✋ AirMath – Air Writing Interface")

st.markdown("Draw digits or operators in air using your **index finger**")

# -------------------------
# Sidebar
# -------------------------
st.sidebar.header("Controls")
start = st.sidebar.checkbox("Start Camera")
clear = st.sidebar.button("Clear Canvas")

# -------------------------
# Session state
# -------------------------
if "canvas" not in st.session_state:
    st.session_state.canvas = np.zeros((480, 640, 3), dtype=np.uint8)

# -------------------------
# MediaPipe setup
# -------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# -------------------------
# Layout
# -------------------------
col1, col2 = st.columns(2)
frame_window = col1.empty()
canvas_window = col2.empty()

# -------------------------
# Camera loop
# -------------------------
if start:
    cap = cv2.VideoCapture(0)

    while start:
        ret, frame = cap.read()
        if not ret:
            st.error("Camera not found")
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]
            h, w, _ = frame.shape

            index_tip = hand.landmark[8]
            x, y = int(index_tip.x * w), int(index_tip.y * h)

            # draw on frame
            cv2.circle(frame, (x, y), 8, (0, 255, 0), -1)

            # draw on canvas
            cv2.circle(st.session_state.canvas, (x, y), 6, (255, 255, 255), -1)

            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        if clear:
            st.session_state.canvas[:] = 0

        frame_window.image(frame, channels="BGR")
        canvas_window.image(st.session_state.canvas, channels="BGR")

    cap.release()

