import numpy as np
import librosa

def lpc(speech, frame_length, frame_skip, order):
    '''
    Perform linear predictive analysis.
    '''
    nframes = (len(speech) - frame_length) // frame_skip + 1

    A = np.zeros((nframes, order + 1))
    excitation = np.zeros((nframes, frame_length))

    for i in range(nframes):
        start = i * frame_skip
        frame = speech[start:start + frame_length]

        # LPC coefficients
        a = librosa.lpc(frame, order=order)
        A[i] = a

        # Prediction error (residual)
        residual = np.convolve(frame, a, mode='same')
        excitation[i] = residual

    return A, excitation


def synthesize(e, A, frame_skip):
    '''
    Synthesize speech from LPC excitation.
    '''
    order = A.shape[1] - 1
    nframes = A.shape[0]

    duration = nframes * frame_skip
    synthesis = np.zeros(duration)

    for i in range(nframes):
        start = i * frame_skip

        frame = np.zeros(frame_skip)

        for n in range(frame_skip):
            idx = start + n

            if idx >= len(e):
                break

            frame[n] = e[idx]

            for k in range(1, order + 1):
                if n - k >= 0:
                    frame[n] -= A[i, k] * frame[n - k]

        synthesis[start:start + frame_skip] = frame

    return synthesis


def robot_voice(excitation, T0, frame_skip):
    '''
    Create robot excitation using impulses.
    '''
    nframes = excitation.shape[0]

    gain = np.sqrt(np.mean(excitation**2, axis=1))

    e_robot = np.zeros(nframes * frame_skip)

    for i in range(nframes):
        start = i * frame_skip

        for n in range(0, frame_skip, T0):
            if start + n < len(e_robot):
                e_robot[start + n] = gain[i]

    return gain, e_robot