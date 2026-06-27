import numpy as np

def major_chord(f, Fs):
    '''
    Generate a one-half-second major chord.
    '''
    N = int(0.5 * Fs)
    n = np.arange(N)

    # Root, major third, and perfect fifth
    f1 = f
    f2 = f * 2**(4/12)   # 4 semitones above
    f3 = f * 2**(7/12)   # 7 semitones above

    x = (
        np.cos(2 * np.pi * f1 * n / Fs) +
        np.cos(2 * np.pi * f2 * n / Fs) +
        np.cos(2 * np.pi * f3 * n / Fs)
    )

    return x


def dft_matrix(N):
    '''
    Create an NxN DFT matrix.
    '''
    n = np.arange(N)
    k = n.reshape((N, 1))
    W = np.exp(-2j * np.pi * k * n / N)
    return W


def spectral_analysis(x, Fs):
    '''
    Find the three loudest frequencies in x.
    '''
    N = len(x)

    # DFT
    X = np.fft.fft(x)

    # Magnitude spectrum (positive frequencies only)
    magnitude = np.abs(X[:N // 2])

    # Frequency axis
    freqs = np.arange(N // 2) * Fs / N

    # Indices of three largest peaks
    indices = np.argsort(magnitude)[-3:]

    # Convert to frequencies and sort
    loudest = np.sort(freqs[indices])

    return loudest[0], loudest[1], loudest[2]