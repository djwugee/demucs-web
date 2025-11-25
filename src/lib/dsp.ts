import * as ort from 'onnxruntime-web';
import { complex as fft } from 'fft.js';

// STFT parameters
const N_FFT = 4096;
const N_HOP = 1024;

// Hanning window function
function hannWindow(length: number): Float32Array {
  const window = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    window[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (length - 1)));
  }
  return window;
}

// Pad the audio signal to mimic torch.stft with center=True and pad_mode='reflect'
function pad(audio: Float32Array): Float32Array {
  const padding = N_FFT / 2;
  const padded = new Float32Array(audio.length + 2 * padding);

  // Copy original audio into the center of the padded array
  padded.set(audio, padding);

  // Apply reflective padding to the left side
  for (let i = 0; i < padding; i++) {
    const padIndex = padding - 1 - i;
    const audioIndex = i + 1;
    padded[padIndex] = audio[audioIndex];
  }

  // Apply reflective padding to the right side
  const rightStart = padding + audio.length;
  for (let i = 0; i < padding; i++) {
    const padIndex = rightStart + i;
    const audioIndex = audio.length - 2 - i;
    padded[padIndex] = audio[audioIndex];
  }

  return padded;
}

// Perform the Short-Time Fourier Transform (STFT)
export function stft(audio: [Float32Array, Float32Array]): ort.Tensor {
  const [left, right] = audio;
  const paddedLeft = pad(left);
  const paddedRight = pad(right);
  const window = hannWindow(N_FFT);
  const numFrames = Math.floor((paddedLeft.length - N_FFT) / N_HOP) + 1;
  const spectrogram = new Float32Array(numFrames * (N_FFT / 2 + 1) * 4);

  const fftInstance = new fft(N_FFT, false);

  for (let i = 0; i < numFrames; i++) {
    const frameLeft = paddedLeft.slice(i * N_HOP, i * N_HOP + N_FFT);
    const frameRight = paddedRight.slice(i * N_HOP, i * N_HOP + N_FFT);
    // Apply window
    for (let j = 0; j < N_FFT; j++) {
      frameLeft[j] *= window[j];
      frameRight[j] *= window[j];
    }
    // Perform FFT
    const outLeft = fftInstance.createComplexArray();
    const outRight = fftInstance.createComplexArray();
    fftInstance.transform(outLeft, frameLeft);
    fftInstance.transform(outRight, frameRight);

    // Convert to CAC format (R1, I1, R2, I2)
    for (let j = 0; j < N_FFT / 2 + 1; j++) {
      const baseIndex = i * (N_FFT / 2 + 1) * 4 + j * 4;
      spectrogram[baseIndex] = outLeft[j * 2]; // Real L
      spectrogram[baseIndex + 1] = outLeft[j * 2 + 1]; // Imaginary L
      spectrogram[baseIndex + 2] = outRight[j * 2]; // Real R
      spectrogram[baseIndex + 3] = outRight[j * 2 + 1]; // Imaginary R
    }
  }

  return new ort.Tensor('float32', spectrogram, [1, 4, N_FFT / 2 + 1, numFrames]);
}

// Perform the Inverse Short-Time Fourier Transform (iSTFT)
export function istft(spectrogram: ort.Tensor): [Float32Array, Float32Array] {
    const [_, __, numBins, numFrames] = spectrogram.dims;
    const audioLeft = new Float32Array(numFrames * N_HOP + N_FFT).fill(0);
    const audioRight = new Float32Array(numFrames * N_HOP + N_FFT).fill(0);
    const window = hannWindow(N_FFT);
    const fftInstance = new fft(N_FFT, true);

    for (let i = 0; i < numFrames; i++) {
        const frameData = spectrogram.data.slice(i * numBins * 4, (i + 1) * numBins * 4);
        const complexFrameLeft = fftInstance.createComplexArray();
        const complexFrameRight = fftInstance.createComplexArray();

        // Reconstruct full spectrum for IFFT
        for (let j = 0; j < numBins; j++) {
            complexFrameLeft[j * 2] = frameData[j * 4];
            complexFrameLeft[j * 2 + 1] = frameData[j * 4 + 1];
            complexFrameRight[j * 2] = frameData[j * 4 + 2];
            complexFrameRight[j * 2 + 1] = frameData[j * 4 + 3];
        }
        for (let j = 1; j < numBins - 1; j++) {
            complexFrameLeft[(N_FFT - j) * 2] = frameData[j * 4];
            complexFrameLeft[(N_FFT - j) * 2 + 1] = -frameData[j * 4 + 1];
            complexFrameRight[(N_FFT - j) * 2] = frameData[j * 4 + 2];
            complexFrameRight[(N_FFT - j) * 2 + 1] = -frameData[j * 4 + 3];
        }


        const outLeft = fftInstance.createComplexArray();
        const outRight = fftInstance.createComplexArray();
        fftInstance.transform(outLeft, complexFrameLeft);
        fftInstance.transform(outRight, complexFrameRight);

        for (let j = 0; j < N_FFT; j++) {
            audioLeft[i * N_HOP + j] += outLeft[j * 2] * window[j];
            audioRight[i * N_HOP + j] += outRight[j * 2] * window[j];
        }
    }

    // Unpad
    const padding = N_FFT / 2;
    return [
      audioLeft.slice(padding, audioLeft.length - padding),
      audioRight.slice(padding, audioRight.length - padding),
    ];
}
