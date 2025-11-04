import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt


aruco_dict = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_5X5_50)
marker_id = 1
marker_size = 200

marker_image = cv.aruco.generateImageMarker(aruco_dict, marker_id, marker_size)

cv.imwrite("marker2.png", marker_image)
