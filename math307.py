import numpy as np
from numpy import block
from numpy.random import randint, randn

from scipy.linalg import solve

def matrix(A):
    "Create a matrix from a list of lists of numbers such as: matrix([[a,b],[c,d]])."
    return np.matrix(A,dtype=float)

def column(v):
    "Create a column vector from a list of numbers."
    return matrix(v).T
    
def addrows(A,c,i,j):
    "Add c times row i to row j."
    B = A.copy()
    B[j,:] = c*B[i,:] + B[j,:]
    return B

def switchrows(A,i,j):
    "Switch rows i and j."
    B = A.copy()
    rowi = A[i,:]
    rowj = A[j,:]
    B[j,:] = rowi
    B[i,:] = rowj
    return B

def scalerow(A,c,i):
    "Multiply row i by c."
    B = A.copy()
    B[i,:] = c*B[i,:]
    return B

def rref(A):
    n,m = A.shape
    pivot = 0
    for j in range(m):
        i = np.argmax(np.abs(A[pivot:,j])) + pivot
        if A[i,j] == 0:
            continue
        if i != pivot:
            A = switchrows(A,i,pivot)
        A = scalerow(A,1/A[pivot,j],pivot)
        for k in range(n):
            if k == pivot:
                continue
            A = addrows(A,-A[k,j],pivot,k)
        A[:,j] = 0.
        A[pivot,j] = 1.
        pivot += 1
        if pivot == n:
            break
    A = A + 0.
    return A