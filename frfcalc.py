import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

# 1. LOAD AND CLEAN THE DATA
column_names = [
    "Frequency (Hz)",
    "Amplitude (m/s^2)",
    "Phase Angle (deg)",
    "Real (m/s^2)",
    "Imaginary (m/s^2)",
]

# Using 'latin-1' encoding to safely handle symbols like (deg) or (m/s^2)
df = pd.read_csv(
    "cavitysim01.txt",
    skiprows=1,
    sep=r"\s+",
    names=column_names,
    encoding="latin-1",
)

f_data = df["Frequency (Hz)"].values
real_data = df["Real (m/s^2)"].values
imag_data = df["Imaginary (m/s^2)"].values


# 2. SCALE NORMALIZATION (Crucial for multi-variable fitting)
# Real is ~1e-5 while Imag is ~1e-8. We scale both to a max magnitude of 1.0
# so the optimization algorithm treats their errors with equal importance.
scale_real = np.max(np.abs(real_data))
scale_imag = np.max(np.abs(imag_data))

real_scaled = real_data / scale_real
imag_scaled = imag_data / scale_imag

y_data_combined = np.hstack((real_scaled, imag_scaled))


# 3. DEFINE THE PHYSICAL STIFFNESS-REGIME MODEL
def dynamic_stiffness_model(f, c1, c2, d1, d2):
    """Computes the low-frequency response trends.

    Real is an even function (parabolic w^2).
    Imaginary is an odd function (cubic w^3 due to acceleration).
    """
    omega = 2 * np.pi * f

    # Real component: static offset + parabolic acceleration rise
    H_real = c1 + c2 * (omega**2)

    # Imaginary component: linear damping + cubic acceleration curvature
    H_imag = d1 * omega + d2 * (omega**3)

    return H_real, H_imag


def fit_wrapper(f, c1, c2, d1, d2):
    """Formats the model outputs to match our scaled, stacked data array."""
    H_real, H_imag = dynamic_stiffness_model(f, c1, c2, d1, d2)
    return np.hstack((H_real / scale_real, H_imag / scale_imag))


# 4. RUN THE CURVE FIT
# Initial guess for [c1, c2, d1, d2].
# Negative guesses for d1 and d2 because your imaginary data curves downward.
initial_guess = [1.0, 1.0, -1.0, -1.0]

popt, pcov = curve_fit(fit_wrapper, f_data, y_data_combined, p0=initial_guess)
c1_opt, c2_opt, d1_opt, d2_opt = popt


# 5. PRINT RESULTS
print("--- OPTIMIZED COEFFICIENTS ---")
print(f"Static Offset Coefficient (c1): {c1_opt:.4e}")
print(f"Parabolic Real Coeff      (c2): {c2_opt:.4e}")
print(f"Linear Damping Coeff      (d1): {d1_opt:.4e}")
print(f"Cubic Imaginary Coeff     (d2): {d2_opt:.4e}")


# 6. GENERATE FITTED DATA FOR PLOTTING
f_fit = np.linspace(f_data.min(), f_data.max(), 300)
H_real_fit, H_imag_fit = dynamic_stiffness_model(
    f_fit, c1_opt, c2_opt, d1_opt, d2_opt
)


# 7. VISUALIZE THE FITS
plt.figure(figsize=(12, 5))

# Real Component Plot
plt.subplot(1, 2, 1)
plt.scatter(f_data, real_data, color="red", alpha=0.6, label="Experimental Real")
plt.plot(
    f_fit,
    H_real_fit,
    color="blue",
    linewidth=2,
    label=f"Fit ($c_1 + c_2\\omega^2$)",
)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Real (m/s^2)")
plt.title("Real Component Fit (Parabolic)")
plt.legend()
plt.grid(True)

# Imaginary Component Plot
plt.subplot(1, 2, 2)
plt.scatter(
    f_data, imag_data, color="red", alpha=0.6, label="Experimental Imag"
)
plt.plot(
    f_fit,
    H_imag_fit,
    color="blue",
    linewidth=2,
    label=f"Fit ($d_1\\omega + d_2\\omega^3$)",
)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Imaginary (m/s^2)")
plt.title("Imaginary Component Fit (Cubic)")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()