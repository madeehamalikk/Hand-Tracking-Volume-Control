import cv2
import time
import numpy as np
import HandTrackingModule as htm
import math
from pycaw.pycaw import AudioUtilities


wCam, hCam = 640, 480       #Camera Dimensions in pixels, Height and Width of the Camera

cap=cv2.VideoCapture(0)
cap.set(3, wCam)        #3 (CAP_PROP_FRAME_WIDTH), and 4 (CAP_PROP_FRAME_HEIGHT) are property ids for frame width and height
cap.set(4, hCam)

pTime = 0

detector = htm.HandDetector(detection_confidence=0.8)



device = AudioUtilities.GetSpeakers()
volume = device.EndpointVolume
print(f"Audio output: {device.FriendlyName}")
# print(f"- Muted: {bool(volume.GetMute())}")
print(f"- Volume level: {volume.GetMasterVolumeLevel()} dB")
print(f"- Volume range: MinVolume {volume.GetVolumeRange()[0]} dB - MaxVolume {volume.GetVolumeRange()[1]} dB")         #Volume Range: -65.25 dB - 0.0 dB
minVol = 0.0
maxVol = 1.0

# # or work with the 0-100 scale the Windows volume mixer uses:
# print(f"- Volume: {device.volume_percent:.0f}%")
# device.volume_percent = 50
# # and with the mute state as a plain bool:
# print(f"- Muted: {device.muted}")
# device.muted = False

vol = 0
volBar = 400
volPerc=0

while True:
    success, img = cap.read()
    img = detector.findHands(img)
    lmList = detector.findPosition(img, draw = False)

    if len(lmList) != 0:
        # print(lmList[4], lmList[8])     #landmarks for the tips of thumb and index finger 

        x1, y1 = lmList[4][1], lmList[4][2]     #Thumb's coordinates
        x2, y2 = lmList[8][1], lmList[8][2]     #Index Finger's coordinates
        cx, cy = (x1+x2)//2, (y1+y2)//2     #Center of the line

        cv2.circle(img, (x1, y1), 7, (255, 0, 255), cv2.FILLED)
        cv2.circle(img, (x2, y2), 7, (255, 0, 255), cv2.FILLED)
        cv2.line(img, (x1,y1), (x2, y2), (255, 0, 255), 2)
        cv2.circle(img, (cx, cy), 7, (255, 0, 255), cv2.FILLED)

        length = math.hypot(x2-x1, y2-y1)       #Hand Range: 22, 180
        #print(length)

        vol=np.interp(length, [22, 180], [minVol, maxVol])
        volBar=np.interp(length, [22, 180], [400, 150])
        volPerc=vol*100 

        #print (int(length), vol)
        volume.SetMasterVolumeLevelScalar(vol, None)

        if length < 22:
                     cv2.circle(img, (cx, cy), 7, (0, 255, 0), cv2.FILLED)


    cv2.rectangle(img, (50, 150), (80, 400), (0,255,0), 2)
    cv2.rectangle(img, (50, int(volBar)), (80, 400), (0,255,0), cv2.FILLED)

    cv2.putText(
            img, f'Volume: {int(volPerc)}', (90, 400), 
            cv2.FONT_HERSHEY_COMPLEX, 1, (238, 130, 238), 2
        )


    cTime = time.time()
    fps = 1/(cTime-pTime)
    pTime = cTime

    cv2.putText(
        img, f'FPS: {int(fps)}', (40, 50), 
        cv2.FONT_HERSHEY_COMPLEX, 1, (128, 0, 255), 2
    )

    cv2.imshow("Img", img)
    if cv2.waitKey(1) & 0xFF == ord('q' or 'Q'):       #Press Q to close the camera
            break