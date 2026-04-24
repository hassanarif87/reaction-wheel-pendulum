import control as ct
import numpy as np
import matplotlib.pyplot as plt

def get_pole_zero_plot(sys, num_states):
    """Get the pole-zero map of the system."""
    poles, zeros = ct.pzmap(sys, plot=False)
    return poles, zeros

def plot_pole_zero(poles, zeros):
    """Plot the pole-zero map."""
    plt.scatter(poles.real, poles.imag, marker='x', label='Poles')
    plt.scatter(zeros.real, zeros.imag, marker='o', label='Zeros')
    plt.axhline(0)
    plt.axvline(0)
    plt.xlabel("Real")
    plt.ylabel("Imag")
    plt.title("Pole-Zero Map")
    plt.legend()
    plt.grid()
    plt.show()