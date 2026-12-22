import cv2
import mediapipe as mp
import time
import os

class HandDetector:
    def __init__(self, max_hands=2, detection_confidence=0.5, tracking_confidence=0.5):
        self.max_hands = max_hands

        #initialize mediapipe 

        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        #Locate the model file relative to this module

        model_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "hand_landmarker.task"
        )

        options = HandLandmarkerOptions(
            base_options = BaseOptions(model_asset_path = model_path),
            running_mode = VisionRunningMode.VIDEO,
            num_hands = self.max_hands,
            min_hand_detection_confidence = detection_confidence, 
            min_tracking_confidence = tracking_confidence
        )

        self.hands = HandLandmarker.create_from_options(options)
        self.results = None
        self.timestamp = 0

        #Hand Landmark Connections
        self.connections = [
            (0,1), (1,2), (2,3), (3,4),
            (0,5), (5,6), (6,7), (7,8),
            (5,9), (9,10), (10,11), (11,12),
            (9,13), (13,14), (14,15), (15,16),
            (13,17), (17,18), (18,19), (19,20),
            (0,17)
        ]

    def findHands(self, img, draw=True):

        #convert BGR to RGB
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        #convert image to MediaPipe format
        mpImage = mp.Image(
            image_format = mp.ImageFormat.SRGB,
            data = imgRGB
        )

        #generate increasing timestamps
        self.timestamp = max(
            self.timestamp + 1,
            time.monotonic_ns() // 1_000_000
        )

        #detect hands
        self.results = self.hands.detect_for_video(
            mpImage, self.timestamp
        )

        #draw landmarks and connections
        if self.results.hand_landmarks and draw:
            h, w, c, = img.shape

            for handLms in self.results.hand_landmarks:
                for lm in handLms:
                    cx, cy = int(lm.x*w), int(lm.y*h)

                    cv2.circle(
                        img, (cx,cy), 3, (255, 0, 255), cv2.FILLED
                    )

                for connection in self.connections:
                    start = handLms[connection[0]]
                    end = handLms[connection[1]]

                    x1, y1 = int(start.x*w), int(start.y*h)
                    x2, y2 = int(end.x*w), int(end.y*h)

                    cv2.line(
                        img, (x1,y1), (x2,y2), (0, 255, 0), 1
                    )
        return img

    def findPosition(self, img, draw=True):
        lmList = []
        bbox = []

        if self.results and self.results.hand_landmarks:
                h, w, c = img.shape

                for handLms in self.results.hand_landmarks:

                    xList = []
                    yList = []

                    for id, lm in enumerate(handLms):
                        cx, cy = int(lm.x*w), int(lm.y*h)

                        xList.append(cx)
                        yList.append(cy)

                        lmList.append([id, cx, cy])

                    #calculate bounding box
                    xmin, xmax = min(xList), max(xList)
                    ymin, ymax = min(yList), max(yList)

                    bbox = [xmin, ymin, xmax, ymax]

                    if draw:
                        cv2.rectangle(
                            img, 
                            (xmin-20, ymin-20), (xmax+20, ymax+20), 
                            (0,255,0), 2
                        )
        return lmList

    def close(self):
        self.hands.close()







    