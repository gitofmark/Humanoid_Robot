import cv2
import numpy as np
from pyzbar.pyzbar import decode

def QRDecode(index=0):
    cap = cv2.VideoCapture(index)
    cap.set(3, 640) #width of frame
    cap.set(4, 480) #height of frame

    while True:
        ret,img = cap.read()
        for barcode in decode(img):
            mydata = barcode.data.decode('utf-8')
            print(mydata)
            pts = np.array([barcode.polygon], np.int32)
            pts = pts.reshape((-1, 1, 2))
            cv2.polylines(img, [pts], True, (255, 0, 255), 5)
            pts2 = barcode.rect
            cv2.putText(img, mydata, (pts2[0], pts2[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 255), 2)
        cv2.imshow('Result', img)
        cv2.waitKey(1)
    cv2.destroyAllWindows()

