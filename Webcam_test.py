import cv2
print(cv2.__version__)

vStream=cv2.VideoCapture(0)

while True:
    if not vStream.isOpened():
        print("Could not open webcam")
        break
    else :
        ret, frame = vStream.read()
        if ret:
            cv2.imshow("Webcam Test", frame)
            if cv2.waitKey(1)&0xFF == ord("q"):
                break
        else:
            print("could not read frame")
            break
vStream.release()
cv2.destroyAllWindows()
