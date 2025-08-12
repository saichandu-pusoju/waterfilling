import numpy as np
import matplotlib.pyplot as plt
from mimo_capacity_utils import opt_capacity, eq_capacity

def main():
    rng = np.random.default_rng(0)
    SNRdB = np.arange(-10, 11, 1)
    SNR = 10**(SNRdB/10)
    num_blocks = 10
    r = t = 4

    cap_opt = np.zeros_like(SNR, dtype=float)
    cap_eq  = np.zeros_like(SNR, dtype=float)

    for _ in range(num_blocks):
        H = (rng.standard_normal((r,t)) + 1j*rng.standard_normal((r,t))) / np.sqrt(2.0)
        for i, snr in enumerate(SNR):
            cap_opt[i] += opt_capacity(H, snr)
            cap_eq[i]  += eq_capacity(H, snr)

    cap_opt /= num_blocks
    cap_eq  /= num_blocks

    plt.figure()
    plt.plot(SNRdB, cap_opt, marker='s', linewidth=2.0, label='Optimal (Water-Filling)')
    plt.plot(SNRdB, cap_eq,  marker='o', linestyle='-.', linewidth=2.0, label='Equal Power')
    plt.grid(True)
    plt.xlabel('SNR (dB)')
    plt.ylabel('Capacity (b/s/Hz)')
    plt.title('4x4 MIMO Capacity vs SNR')
    plt.legend()
    plt.savefig('mimo_capacity_vs_snr_py.png', dpi=160, bbox_inches='tight')

if __name__ == '__main__':
    main()
