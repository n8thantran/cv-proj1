import cv2
import mediapipe as mp
import time


class handDetector():
    def __init__(self, mode=False, maxHands=2, detectionCon=0.5, trackCon=0.5):
        self.mode = mode
        self.maxHands = maxHands
        self.detectionCon = detectionCon
        self.trackCon = trackCon

        self.mpHands = mp.solutions.hands
        self.hands = self.mpHands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.maxHands,
            min_detection_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon
        )
        self.mpDraw = mp.solutions.drawing_utils

    def findHands(self, img, draw=True):
        # Flip the image horizontally for a mirror effect
        img = cv2.flip(img, 1)
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(imgRGB)
        # print(results.multi_hand_landmarks)

        # Don't draw the full hand skeleton - we'll draw individual points in findAllHands
        # if self.results.multi_hand_landmarks:
        #     for handLms in self.results.multi_hand_landmarks:
        #         if draw:
        #             self.mpDraw.draw_landmarks(img, handLms,
        #                                        self.mpHands.HAND_CONNECTIONS)
        return img

    def findPosition(self, img, handNo=0, draw=True, color =  (255, 0, 255), z_axis=False):

        lmList = []
        if self.results.multi_hand_landmarks:
            myHand = self.results.multi_hand_landmarks[handNo]
            for id, lm in enumerate(myHand.landmark):
             #   print(id, lm)
                h, w, c = img.shape
                if z_axis == False:
                   cx, cy = int(lm.x * w), int(lm.y * h)
                    # print(id, cx, cy)
                   lmList.append([id, cx, cy])
                elif z_axis:
                    cx, cy, cz = int(lm.x * w), int(lm.y * h), round(lm.z,3)
                    # print(id, cx, cy, cz)
                    lmList.append([id, cx, cy, cz])

                if draw:
                    cv2.circle(img, (cx, cy),5,color, cv2.FILLED)

        return lmList

    def findAllHands(self, img, draw=True, z_axis=False):
        """
        Find positions of all detected hands and return with hand labels (Left/Right)
        """
        allHands = []
        if self.results.multi_hand_landmarks:
            for handIdx, handLms in enumerate(self.results.multi_hand_landmarks):
                # Get hand label (Left or Right) - no need to swap since we process flipped image
                handLabel = "Unknown"
                if self.results.multi_handedness:
                    handLabel = self.results.multi_handedness[handIdx].classification[0].label
                
                # Get hand landmarks
                lmList = []
                h, w, c = img.shape
                thumb_tip_pos = None
                index_tip_pos = None
                
                for id, lm in enumerate(handLms.landmark):
                    if z_axis == False:
                        cx, cy = int(lm.x * w), int(lm.y * h)
                        lmList.append([id, cx, cy])
                    elif z_axis:
                        cx, cy, cz = int(lm.x * w), int(lm.y * h), round(lm.z, 3)
                        lmList.append([id, cx, cy, cz])
                    
                    # Store positions for drawing lines
                    if id == 4:  # thumb tip
                        thumb_tip_pos = (cx, cy)
                    elif id == 8:  # index finger tip
                        index_tip_pos = (cx, cy)
                
                if draw and thumb_tip_pos and index_tip_pos:
                    # Draw smooth anti-aliased line between thumb and index finger tips
                    cv2.line(img, thumb_tip_pos, index_tip_pos, (255, 255, 255), 4, cv2.LINE_AA)
                    
                    # Draw smooth circles with anti-aliasing
                    cv2.circle(img, thumb_tip_pos, 10, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(img, index_tip_pos, 10, (255, 255, 255), -1, cv2.LINE_AA)
                    
                    # Add subtle border/glow effect
                    cv2.circle(img, thumb_tip_pos, 12, (200, 200, 200), 2, cv2.LINE_AA)
                    cv2.circle(img, index_tip_pos, 12, (200, 200, 200), 2, cv2.LINE_AA)
                
                # Add hand info to list
                allHands.append({
                    "label": handLabel,
                    "landmarks": lmList,
                    "handIndex": handIdx
                })
        
        return allHands


def main():
    pTime = 0
    cTime = 0
    
    # Try different camera indices to find an available camera
    cap = None
    for camera_index in [0, 1, 2]:
        cap = cv2.VideoCapture(camera_index)
        if cap.isOpened():
            print(f"Successfully opened camera at index {camera_index}")
            break
        cap.release()
    
    if cap is None or not cap.isOpened():
        print("Error: Could not open any camera")
        return
    
    detector = handDetector(maxHands=2)
    while True:
        success, img = cap.read()
        
        # Check if frame was successfully captured
        if not success or img is None:
            print("Error: Could not read frame from camera")
            break
            
        img = detector.findHands(img)
        allHands = detector.findAllHands(img, z_axis=True, draw=True)
        
        # Print information about detected hands
        if len(allHands) > 0:
            for hand in allHands:
                handLabel = hand["label"]
                landmarks = hand["landmarks"]
                if len(landmarks) > 4:  # Make sure we have enough landmarks
                    print(f"{handLabel} Hand - Thumb tip: {landmarks[4]}")
        
        # Also keep the old method for compatibility
        lmList = detector.findPosition(img, z_axis=True, draw=False)

        cTime = time.time()
        fps = 1 / (cTime - pTime)
        pTime = cTime

        cv2.putText(img, str(int(fps)), (10, 70), cv2.FONT_HERSHEY_PLAIN, 3,
                    (255, 0, 255), 3)

        cv2.imshow("Image", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Clean up
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()