import numpy as np

def VAD(waveform, Fs):
    '''
    Extract segments whose frame energy is greater than 10% of the maximum.
    '''
    frame_length = int(0.025 * Fs)   # 25 ms
    step = int(0.010 * Fs)           # 10 ms

    energies = []
    starts = []

    for start in range(0, len(waveform) - frame_length + 1, step):
        frame = waveform[start:start + frame_length]
        energies.append(np.sum(frame ** 2))
        starts.append(start)

    energies = np.array(energies)
    threshold = 0.1 * np.max(energies)

    segments = []

    for energy, start in zip(energies, starts):
        if energy > threshold:
            segments.append(waveform[start:start + frame_length])

    return segments


def segments_to_models(segments, Fs):
    '''
    Create one average log-spectrum model for each speech segment.
    '''
    models = []

    frame_length = int(0.004 * Fs)   # 4 ms
    step = int(0.002 * Fs)           # 2 ms

    for segment in segments:

        # Pre-emphasis
        emphasized = np.append(segment[0], segment[1:] - 0.97 * segment[:-1])

        # Framing
        num_frames = (len(emphasized) - frame_length) // step + 1
        frames = np.zeros((num_frames, frame_length))

        for i in range(num_frames):
            start = i * step
            frames[i] = emphasized[start:start + frame_length]

        # Magnitude spectrum
        mstft = np.abs(np.fft.fft(frames, axis=1))

        # Keep low-frequency half
        mstft = mstft[:, :frame_length // 2]

        # Convert to log spectrum
        mstft = np.maximum(mstft, 1e-10)
        logspec = 20 * np.log10(mstft)

        # Average spectrum
        model = np.mean(logspec, axis=0)

        models.append(model)

    return models


def recognize_speech(testspeech, Fs, models, labels):
    '''
    Recognize speech using cosine similarity.
    '''
    test_segments = VAD(testspeech, Fs)
    test_models = segments_to_models(test_segments, Fs)

    sims = np.zeros((len(models), len(test_models)))
    test_outputs = []

    for j, test in enumerate(test_models):

        best_index = 0
        best_score = -1

        for i, model in enumerate(models):

            score = np.dot(model, test) / (
                np.linalg.norm(model) * np.linalg.norm(test)
            )

            sims[i, j] = score

            if score > best_score:
                best_score = score
                best_index = i

        test_outputs.append(labels[best_index])

    return sims, test_outputs