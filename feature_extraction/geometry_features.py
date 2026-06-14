import numpy as np


def euclidean(p1, p2):
    return np.linalg.norm(p1 - p2)


def compute_ear(eye):
    A = euclidean(eye[1], eye[5])
    B = euclidean(eye[2], eye[4])
    C = euclidean(eye[0], eye[3])

    return (A + B) / (2.0 * C)


def compute_mar(mouth):
    A = euclidean(mouth[13], mouth[19])
    B = euclidean(mouth[14], mouth[18])
    C = euclidean(mouth[15], mouth[17])

    D = euclidean(mouth[12], mouth[16])

    return (A + B + C) / (2.0 * D)