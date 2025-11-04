import numpy as np
import cv2 as cv

square_sidelength = 0.025
objp = np.zeros((9*6,3),np.float32)
objp[:,:2] = np.mgrid[0:9, 0:6].T.reshape(-1,2)
criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
calibrated = False
calculated = False


objpoints = []
imgpoints = []

cap = cv.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open camera")
    cap.release()
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Couldn't receive frame")
        break
    gray = cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
    ret, corners = cv.findChessboardCorners(gray,(9,6),None)

    if ret == True:
        corners2 = cv.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)
        cv.drawChessboardCorners(frame,(9,6), corners2,True)
        if cv.waitKey(1)&0XFF == ord("s"):
            objpoints.append(objp*square_sidelength)
            imgpoints.append(corners2)
            if len(objpoints)>10 and not calibrated:
                ret,mtx,dist,rvecs,tvecs=cv.calibrateCamera(objpoints,imgpoints,(gray.shape[1],gray.shape[0]),None,None)
                calibrated = True
            
            if calibrated:
                if not calculated:
                    h,w = gray.shape[0], gray.shape[1]
                    newcameramtx, roi = cv.getOptimalNewCameraMatrix(mtx, dist, (w,h), 1,(w,h))
                    mapx, mapy = cv.initUndistortRectifyMap(mtx, dist, None, newcameramtx, (w,h), 5)
                    calculated = True
                    np.savez("Cam_CalibrationData.npz",mtx=mtx, dist=dist, rvecs=rvecs, tvecs=tvecs)
                    print("Calibration data has been saved to Cam_CalibrationData.npz")
                undistorted = cv.remap(frame,mapx,mapy,cv.INTER_LINEAR)

                x,y,w,h = roi
                cv.imshow("Calibrated Image",undistorted)

    cv.imshow("Camera Stream with detected checkerboard", frame)

cap.release()
