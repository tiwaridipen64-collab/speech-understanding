import numpy as np
import torch
import torch.nn as nn

def get_features(waveform, Fs):
    '''
    Get features from a waveform.
    '''
    # Pre-emphasis
    waveform = np.append(waveform[0], waveform[1:] - 0.97 * waveform[:-1])

    # ----- Spectrogram -----
    frame_length = int(0.004 * Fs)   # 4 ms
    step = int(0.002 * Fs)           # 2 ms

    num_frames = (len(waveform) - frame_length) // step + 1
    frames = np.zeros((num_frames, frame_length))

    for i in range(num_frames):
        start = i * step
        frames[i] = waveform[start:start + frame_length]

    spectrum = np.abs(np.fft.fft(frames, axis=1))

    # Keep only the low-frequency half
    features = spectrum[:, :frame_length // 2]

    # ----- VAD -----
    vad_length = int(0.025 * Fs)     # 25 ms
    vad_step = int(0.010 * Fs)       # 10 ms

    energies = []

    for start in range(0, len(waveform) - vad_length + 1, vad_step):
        frame = waveform[start:start + vad_length]
        energies.append(np.sum(frame ** 2))

    energies = np.array(energies)
    threshold = 0.1 * np.max(energies)

    labels = np.zeros(num_frames, dtype=int)

    label = 1
    feature_start = 0

    for energy in energies:
        if energy > threshold:
            feature_end = min(feature_start + 5, num_frames)
            labels[feature_start:feature_end] = label
            label += 1
        feature_start += 5

    return features, labels


def train_neuralnet(features, labels, iterations):
    '''
    Train a simple neural network.
    '''
    x = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)

    nfeats = features.shape[1]
    nlabels = int(np.max(labels)) + 1

    model = nn.Sequential(
        nn.LayerNorm(nfeats),
        nn.Linear(nfeats, nlabels)
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    lossvalues = np.zeros(iterations)

    for i in range(iterations):
        optimizer.zero_grad()

        output = model(x)
        loss = criterion(output, y)

        loss.backward()
        optimizer.step()

        lossvalues[i] = loss.item()

    return model, lossvalues


def test_neuralnet(model, features):
    '''
    Test the neural network.
    '''
    x = torch.tensor(features, dtype=torch.float32)

    with torch.no_grad():
        output = model(x)
        probabilities = torch.softmax(output, dim=1).detach().numpy()

    return probabilities