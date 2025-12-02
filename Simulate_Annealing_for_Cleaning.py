#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov  4 12:00:29 2025

@author: kendra
"""

#Simulate Annealing for PCA-Gaussian Cleaning Method

#Libraries
import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
import math
import os
import time
import h5py
import re
import random

from sklearn.decomposition import PCA
from scipy.signal import spectrogram
from scipy.signal.windows import gaussian
from scipy.signal import convolve



file_path = "Representative Rec/hdf5_python_form/Slice2_0Mg_11-9-20_exported_resample_100.h5"

def call(file_path):
    with h5py.File(file_path, "r") as f:
        FileInfo = f["channels"]    
                                  
        numCh = len(FileInfo.keys())   
        ChNames = list(f["channels"].keys())
        numCol = len(f[f"channels/{ChNames[1]}/signal"][:]) 
        sampRate = f[f"metadata/original/SamplingRate"][()]
        recLen = f[f"metadata/recording_length"][()]
        
        mat = np.zeros([numCh,numCol])
        time = np.linspace(0,recLen,numCol)
        
        for ch in range(0,numCh,1):
            mat[ch,:] = f[f"channels/{ChNames[ch]}/signal"][:]
    return(mat,time,sampRate)

def clean(V,t,sampRate,x):
   #!!!Variables!!!
    numofPC = x[0]
    sigma = x[1]
    sensitivity = x[2]
    window_size=int(sampRate*50)
    fstWindowSize=10
    windowSize = 100
    fstWindowStart=130
    
   #Arrays
    isSeizure=np.zeros(V.shape,dtype=bool)
    
   #Prepare data for PCA
    # Center the data by subtracting the mean
    V_centered = V - np.mean(V)
    # Create a sliding window for analysis
    numWindows = len(V) - windowSize+1
    windowedData = np.zeros([int(numWindows), int(windowSize)])
    
    for i in range(numWindows):
        windowedData[i,:] = V_centered[i:i+windowSize]
    
   #PCA
    pca = PCA()
    pca.fit(windowedData)
    
    PCs=pca.transform(windowedData)[:, 0]
    for i in range(numofPC-1):
        PC=pca.transform(windowedData)[:,i+1]
        PCA_Score = np.multiply(PCs,PC)
        PCs=PCA_Score
    # Create time vector for PCA results
    dif=len(t)-len(PCs)
    t_pca = t[int(0.5*dif):len(PCs)+int(0.5*dif)]
    
   #Gaussian filter
    gaussian_filter = gaussian(window_size, std=sigma)
    # Normalize the filter
    gaussian_filter /= np.sum(gaussian_filter)
    # Apply the filter to the absolute values of the PCA Score
    smoothed_signal = convolve(np.abs(PCA_Score), gaussian_filter, mode='same')
    
   #Checking for Seizure
    #Grab window close to beginning
    ref = smoothed_signal[round(sampRate * fstWindowStart): round(sampRate * (fstWindowStart + fstWindowSize))] 
    thresh = np.mean(ref) + sensitivity * np.std(ref)
    
    justS=np.zeros(smoothed_signal.shape[0])
    
    for i in range(len(smoothed_signal)):
        if abs(smoothed_signal[i])>thresh:
            justS[i]=V[i]
            isSeizure[i]=True
    return(justS,isSeizure)
 
def inIctal(isSeizure,time):
    length=len(isSeizure)
    start=[]
    stop=[]
    for i in range(2,length-2,10):
        if isSeizure[i-1]==False and isSeizure[i]==True:
            start.append(time[i])
        if isSeizure[i-1]==True and isSeizure[i]==False:
            stop.append(time[i])
    
    '''merged_start = []
    merged_stop  = []
    max_gap=100
    
    if len(start)>1 and len(stop)>1:
        #print(stop)
        merged_start.append(start[0])
        merged_stop.append(stop[0])
        for s, e in zip(start[1:], stop[1:]):
            # if the new start is close to the previous stop, merge
            if s - merged_stop[-1] <= max_gap:
                merged_stop[-1] = e  # extend the previous interval
            else:
                merged_start.append(s)
                merged_stop.append(e)
    
    return(merged_start,merged_stop)#'''
    return(start,stop)


#Cost
def cost(signal,sampRate,time,x):
    #Clean data
    global chanofint
    clean20,is20=clean(signal[chanofint,1500:],time,sampRate,x)
    #Start and Stops for seizures
    start,stop=inIctal(is20,time)
    return(abs(len(stop)-9))



#Optimization
x = [0,0,0,0,0]
x_new = [0,0,0,0,0]
cost_current=20
T_start=1
steps=500
T=T_start
x_best=x
cost_best=cost_current


#main
chanofint=110
#Calling in data
signal,time,sampRate=call(file_path)

#Initial x
x = [4,100,300,0,0]

#Simulate Annealing
for _ in range(steps):
    #Number of PCs must be an int over 2
    if T > 0.5:
        if x_new[0] > 4:
            x_new[0]=x[0]+np.random.randint(-1,1)
        else:
            x_new[0]=x[0]+np.random.randint(0,1)#'''
    x_new[1]=x[1]+T*np.random.normal(-50,50)
    x_new[2]=x[2]+T*np.random.normal(-1.5,1.5)
    
    cost_new=cost(signal,sampRate,time,x_new)
    delta=cost_new-cost_current
    
    #Accept if better and maybe if worse
    if (delta < 0) or (random.random()<math.exp(-delta/T)):
        x=x_new
        cost_current=cost_new
        
        #Track best version
        if cost_new<cost_best:
            x_best=x_new
            cost_best=cost_new
    T=T*0.99

print(x_best)
print(cost_best)

