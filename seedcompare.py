# -*- coding: utf-8 -*-
"""
Created on Tue May  5 16:30:58 2026

@author: plato
"""

import numpy as np
import matplotlib.pyplot as plt
from obspy import read
from scipy.signal import windows
from scipy.fft import rfft, rfftfreq
from scipy.signal import welch

#load waveform seed file
amplitudereader = [read("bg5-5control10m.seed"),read("bg5-5cavity10m.seed"),read("bg5-5bbs10m.seed")]
g = 9.80665
scalefactor = (2000000/g)

index = ["Y", "X", "Z"]
names = ["Control", "Cavity", "BB"]

#data analysis and plots for each component and each file
for i in range(len(amplitudereader)):
    for j in range(3):
        print()
        print(f"{names[i]} Data/Plots")
        tr = amplitudereader[i][j]
        data = (tr.data.astype(float)-np.mean(tr.data.astype(float)))/scalefactor
        fs = tr.stats.sampling_rate  # 200 Hz
        print(names[i]," ", index[j], " waveform:")
        #print(f"{fs} Hz - Sampling Rate") 
        #print("Mean:", np.mean(data)/g, " g")
        print("Mean abs:", np.mean(np.abs(data))/g, " g")
        print("RMS:", np.sqrt(np.mean(data**2))/g, " g")
        print("Min/Max:", (np.min(data))/g, (np.max(data))/g, " g")
        window = windows.hann(len(data))
        
        t = amplitudereader[i][j].times()  # time vector in seconds
        #plt.figure(figsize=(20, 4))
        #plt.plot(t, data, color='blue')
        #plt.title(f"{names[i]} Waveform: {amplitudereader[i][j].id}")
        #plt.xlabel("Time (s)")
        #plt.ylabel("Amplitude (m/s^2)")
        #plt.grid(True)
        #plt.tight_layout()
        #plt.show()
        # print(f"plotted {i+1}")
        
        #Welch's method
        datawindowed = data * window
        f, Pxx = welch(data, fs, nperseg=2048)
        
        # -------------------------
        # FFT
        # -------------------------
        N = len(datawindowed)
        yf = rfft(datawindowed)
        xf = rfftfreq(N, 1/fs)
        PSD = (1 / (fs * N)) * np.abs(yf)**2
        ASD = np.sqrt(PSD)
        
        # -------------------------
        # Amplitude spectrum
        # -------------------------
        amplitude = ASD
    
        # -------------------------
        # Plot amplitude-frequency spectrum
        # -------------------------
        plt.figure(figsize=(12, 5))
        plt.semilogy(xf, amplitude)
        plt.title(f"Amplitude Density vs Frequency {amplitudereader[i][j].id}")
        plt.xlabel("Frequency (Hz)")
        plt.ylabel("Amplitude ((m/s^2)/(Hz)^(1/2))")
        plt.xlim(0, fs/2)  # Nyquist limit
        plt.grid()
        plt.show()
    
        # -------------------------
        # Find dominant frequencies
        # -------------------------
        # get top peaks
        
        from scipy.signal import find_peaks
    
        peaks, _ = find_peaks(Pxx, distance=20)  # adjust distance as needed
    
        # Get top 10 peaks - Welch's and then FFT, should be centered at same?
        peak_powers = Pxx[peaks] #find peaks so that we dont double count
        top_peak_indices = peaks[np.argsort(peak_powers)[-10:]]
        
        top_freqs = f[top_peak_indices]
        top_powers = Pxx[top_peak_indices] 
        
        
        plt.figure(figsize=(12, 5))
        plt.semilogy(f, Pxx)
        plt.scatter(top_freqs, top_powers, color='red', label='Top peaks')
        plt.title(f"Welch Power Spectral Density {amplitudereader[i][j].id}")
        plt.xlabel("Frequency (Hz)")
        plt.ylabel("Power ((m/s^2)^2/Hz")
        plt.legend()
        plt.grid()
        plt.show()
        
        #print("Top 10 frequencies (Hz) and power:")
        #for freq, power in zip(top_freqs, top_powers):
         #   print(f"{freq:.3f} Hz  |  Power: {power:.3e}")
        
        
        #indices = np.argsort(amplitude)[-10:]  # top 10 peaks
        #dominant_freqs = xf[indices]
        
        #print(f"Dominant frequencies (Hz) - FFT {amplitudereader[i][j].id}:")
        #print(np.sort(dominant_freqs))