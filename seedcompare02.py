# -*- coding: utf-8 -*-
"""
Multi-condition ambient vibration comparison (Modular Version).
Scans a local data folder for SEED files, prompts for interactive labeling,
and caches assignments in a JSON file to prevent re-typing on future runs.
"""

import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from obspy import read
from scipy.signal import welch

# ── Fixed Sensor Configuration ────────────────────────────────────────────────
SENSITIVITY = 2_000_000   # counts per g
G           = 9.80665     # m/s²
AXES        = ["Y", "X", "Z"]
NPERSEG     = 2048

# ── Folder & Cache Paths ──────────────────────────────────────────────────────
DATA_DIR = Path("./data")
CONFIG_FILE = Path("config.json")

# Ensure the data directory exists
if not DATA_DIR.exists():
    DATA_DIR.mkdir()
    print(f"==> Created directory: '{DATA_DIR}'")
    print("Please drop your .seed files into this folder and re-run the script.")
    sys.exit()

# ── Dynamic File Configuration Selection ──────────────────────────────────────
files_config = {}
use_cached = False

# Check for previously saved configuration
if CONFIG_FILE.exists():
    try:
        with open(CONFIG_FILE, "r") as f:
            cached_config = json.load(f)
        
        # Verify cached files still actually exist in the directory
        if cached_config and all(Path(p).exists() for p in cached_config.values()):
            print("\nFound saved file configuration:")
            for label, path in cached_config.items():
                print(f"  - {label}: {Path(path).name}")
            
            ans = input("\nUse this configuration? [Y/n]: ").strip().lower()
            if ans in ["", "y", "yes"]:
                files_config = cached_config
                use_cached = True
    except Exception as e:
        print(f"Warning: Could not parse config cache ({e}). Proceeding to scan folder.")

# Scan folder if no cached configuration was accepted
if not use_cached:
    seed_files = list(DATA_DIR.glob("*.seed"))
    
    if not seed_files:
        print(f"\n[!] Error: No .seed files found inside '{DATA_DIR}/'.")
        print("Please add your files and try again.")
        sys.exit()
        
    print(f"\n--- Found {len(seed_files)} SEED file(s) inside '{DATA_DIR}' ---")
    print("Assign an experimental label for each file, or leave blank to ignore it.\n")
    
    for filepath in seed_files:
        label = input(f"Label for '{filepath.name}' (e.g., Control, Cavity): ").strip()
        if label:
            files_config[label] = str(filepath)
            
    if not files_config:
        print("[!] No files were selected or labeled. Exiting.")
        exit()
        
    # Ask to cache the configuration for next time
    save_ans = input("\nSave this configuration for future runs? [Y/n]: ").strip().lower()
    if save_ans in ["", "y", "yes"]:
        with open(CONFIG_FILE, "w") as f:
            json.dump(files_config, f, indent=4)
        print(f" Saved config map to {CONFIG_FILE}")

# ── Load Selected Streams ─────────────────────────────────────────────────────
print("\nLoading files into memory...")
streams = {}
for name, path in files_config.items():
    print(f"  Loading {name}...")
    streams[name] = read(path)

# ── Summary Statistics Table ─────────────────────────────────────────────────
print(f"\n{'Condition':<14} {'Axis':<6} {'RMS (g)':>12} {'Peak (g)':>12}")
print("-" * 48)
for name, stream in streams.items():
    for j, axis in enumerate(AXES):
        tr   = stream[j]
        data = (tr.data.astype(float) - np.mean(tr.data)) / SENSITIVITY * G
        rms  = np.sqrt(np.mean(data**2)) / G
        peak = np.max(np.abs(data)) / G
        print(f"{name:<14} {axis:<6} {rms:>12.4e} {peak:>12.4e}")
    print()

# ── One Overlaid ASD Plot Per Axis ───────────────────────────────────────────
print("Generating overlaid frequency domain plots...")
for j, axis in enumerate(AXES):
    plt.figure(figsize=(12, 5))

    for name, stream in streams.items():
        tr   = stream[j]
        fs   = tr.stats.sampling_rate
        data = (tr.data.astype(float) - np.mean(tr.data)) / SENSITIVITY * G

        f, Pxx = welch(data, fs, nperseg=NPERSEG)
        asd    = np.sqrt(Pxx)  # Units: (m/s²) / √Hz

        plt.semilogy(f, asd, lw=0.9, label=name)

    plt.title(f"ASD Comparison — {axis}-axis")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("ASD  [(m/s²) / √Hz]")
    plt.xlim(0, fs / 2)
    plt.legend()
    plt.grid(True, which="both", alpha=0.5)
    plt.tight_layout()

plt.show()