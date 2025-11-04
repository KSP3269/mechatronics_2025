import cv2 as cv
import numpy as np
print(cv.__version__)


try:
    calibration_data = np.load("Cam_CalibrationData.npz")
    mtx = calibration_data["mtx"]
    dist = calibration_data["dist"]
    rvecs = calibration_data["rvecs"]
    tvecs = calibration_data["tvecs"]
    print("Loaded Calibration Data")
except FileNotFoundError:
    print("Could not find Calibration data.")
    exit()

marker_side_length = 0.1
obj_points = np.array([[-marker_side_length/2,marker_side_length/2,0],[marker_side_length/2,marker_side_length/2,0],[marker_side_length/2,-marker_side_length/2,0],[-marker_side_length/2,-marker_side_length/2,0]],dtype=np.float32)

cap=cv.VideoCapture(0)
aruco_dict = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_5X5_50)
parameters = cv.aruco.DetectorParameters()

detector = cv.aruco.ArucoDetector(aruco_dict, parameters)

if __name__ == "__main__":

    while True:
        if not cap.isOpened():
            print("Could not open webcam")
            break
        else :
            ret, frame = cap.read()
            if ret:
                corners, ids, rejected = detector.detectMarkers(frame)

                cv.aruco.drawDetectedMarkers(frame, corners, ids)
                for i in range(len(corners)):
                    result,rvec,tvec=cv.solvePnP(obj_points,corners[i][0],mtx,dist)
                    if result:
                        rvec=rvec.reshape(3)
                        tvec=tvec.reshape(3)
                        cv.drawFrameAxes(frame,mtx,dist,rvec,tvec,marker_side_length*1.5,2)
                        print(f"Marker ID : {ids[i][0]}")
                        print(f"Transltion Vector : {tvec.ravel()}")
                        print(f"Rotation Vector : {rvec.ravel()}")


                cv.imshow("Detected Tags",frame)

                if cv.waitKey(1)&0xFF == ord("q"):
                    break
            else:
                print("could not read frame")
                break
    cap.release()
    cv.destroyAllWindows()
