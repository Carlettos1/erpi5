#!/usr/bin/env python3
import argparse, os
import numpy as np
import matplotlib.pyplot as plt
from common.timers import timer

def gen_ecg(duracion_seg=10, noise=0.05, frecuencia_muestreo=256):
    puntos = duracion_seg * frecuencia_muestreo
    t = np.linspace(0, duracion_seg, puntos)
    frecuencia_cardiaca = 80
    frecuencia_señal = frecuencia_cardiaca / 60

    ruido = noise * np.random.randn(len(t))

    onda_p = 0.1 * np.sin(2*np.pi*frecuencia_señal * t)
    qrs_ancho = 0.05
    qrs_picos = np.array([0.2, 0.4, 0.2])
    qrs = np.zeros(len(t))

    for i in range(len(t)):
        for j in range(len(qrs_picos)):
            # Simulación simple de picos Q, R, S
            posicion_pico = 0.2 + (j * 0.02)
            qrs[i] += qrs_picos[j] * np.exp(-((t[i] % (1 / frecuencia_señal) - posicion_pico) / qrs_ancho)**2)
    
    onda_t = 0.2 * np.sin(2*np.pi*frecuencia_señal*t + np.pi/2)

    ecg = onda_p + qrs + onda_t + ruido
    return t, ecg

def moving_average(x, w=11):
    w = int(max(1, w))
    kernel = np.ones(w)/w
    return np.convolve(x, kernel, mode='same')

def lowpass_fft(x, fs, cutoff=20.0):
    # Filtro pasa-bajos muy simple en frecuencia
    n = x.size
    freqs = np.fft.rfftfreq(n, d=1.0/fs)
    X = np.fft.rfft(x)
    mask = freqs <= cutoff
    X_filtered = X * mask
    y = np.fft.irfft(X_filtered, n=n)
    return y

def run_serial(duracion, frec, save:str):
    fs = 500.0
    with timer("generate_ecg"):
        t, x = gen_ecg(duracion_seg=duracion, frecuencia_muestreo=frec)
    with timer("moving_average"):
        y_ma = moving_average(x, w=21)
    with timer("fft_lowpass"):
        y_lp = lowpass_fft(x, fs=fs, cutoff=20.0)
    if save:
        np.savez_compressed(save, t=t, raw=x, ma=y_ma, lp=y_lp)
    return t, x, y_ma, y_lp

def main():
    ap = argparse.ArgumentParser(description="ECG filtrado y benchmark (serial)")
    ap.add_argument("--duracion", type=int, default=10, help="tiempo de la señal")
    ap.add_argument("--frec", type=int, default=256, help="frecuencia de muestreo de la señal")
    ap.add_argument("--plot", action="store_true", help="guardar gráfico PNG")
    ap.add_argument("--out", type=str, default="", help="guardar numpy .npz comprimido")
    args = ap.parse_args()

    t, x, y_ma, y_lp = run_serial(args.duracion, args.frec, args.out if args.out else None)

    if args.plot:
        plt.figure()
        idx = slice(0, min(5000, x.size))
        plt.plot(t[idx], x[idx], label="raw")
        plt.plot(t[idx], y_ma[idx], label="moving average")
        plt.plot(t[idx], y_lp[idx], label="fft lowpass")
        plt.xlabel("t [s]"); plt.ylabel("amplitud"); plt.legend()
        plt.title("ECG sintético filtrado (vista parcial)")
        plt.tight_layout()
        plt.savefig("01_ecg_filtrado.png", dpi=150)

if __name__ == "__main__":
    main()
