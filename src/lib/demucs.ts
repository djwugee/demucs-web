import * as ort from 'onnxruntime-web';
import { stft, istft } from './dsp';

const SEGMENT_LENGTH = 44100 * 10; // 10 seconds
const OVERLAP_LENGTH = 44100 * 1; // 1 second

// Cross-fade two audio segments
function crossfade(segment1: [Float32Array, Float32Array], segment2: [Float32Array, Float32Array], overlap: number): [Float32Array, Float32Array] {
  const resultL = new Float32Array(segment1[0].length + segment2[0].length - overlap);
  const resultR = new Float32Array(segment1[1].length + segment2[1].length - overlap);
  resultL.set(segment1[0].slice(0, segment1[0].length - overlap));
  resultR.set(segment1[1].slice(0, segment1[1].length - overlap));
  for (let i = 0; i < overlap; i++) {
    const fadeOut = 1 - i / overlap;
    const fadeIn = i / overlap;
    const offset = segment1[0].length - overlap;
    resultL[offset + i] = segment1[0][offset + i] * fadeOut + segment2[0][i] * fadeIn;
    resultR[offset + i] = segment1[1][offset + i] * fadeOut + segment2[1][i] * fadeIn;
  }
  resultL.set(segment2[0].slice(overlap), segment1[0].length - overlap + overlap);
  resultR.set(segment2[1].slice(overlap), segment1[1].length - overlap + overlap);
  return [resultL, resultR];
}

// https://gist.github.com/also/900023
function toWav(float32Array: Float32Array, sampleRate: number) {
  let buffer = new ArrayBuffer(44 + float32Array.length * 2);
  let view = new DataView(buffer);

  // RIFF chunk descriptor
  writeUTFBytes(view, 0, 'RIFF');
  view.setUint32(4, 36 + float32Array.length * 2, true);
  writeUTFBytes(view, 8, 'WAVE');

  // FMT sub-chunk
  writeUTFBytes(view, 12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  // stereo (2 channels)
  view.setUint16(22, 2, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 4, true);
  view.setUint16(32, 4, true);
  view.setUint16(34, 16, true);

  // data sub-chunk
  writeUTFBytes(view, 36, 'data');
  view.setUint32(40, float32Array.length * 2, true);

  // write the PCM samples
  let lng = float32Array.length;
  let index = 44;
  let volume = 1;
  for (let i = 0; i < lng; i++) {
      view.setInt16(index, float32Array[i] * (0x7FFF * volume), true);
      index += 2;
  }

  return new Blob([view], { type: 'audio/wav' });
}

function writeUTFBytes(view: DataView, offset: number, string: string) {
  let lng = string.length;
  for (let i = 0; i < lng; i++) {
      view.setUint8(offset + i, string.charCodeAt(i));
  }
}

export async function separate(file: File, twoStems: boolean): Promise<Blob[]> {
  const model = twoStems ? '/htdemucs_optimized.onnx' : '/htdemucs.onnx';
  const session = await ort.InferenceSession.create(model);

  const audioBuffer = await file.arrayBuffer();
  const audioContext = new AudioContext();
  const decodedAudio = await audioContext.decodeAudioData(audioBuffer);
  const audioData: [Float32Array, Float32Array] = [
    decodedAudio.getChannelData(0),
    decodedAudio.getChannelData(1),
  ];

  // Process audio in segments
  const segmentsL = [];
  const segmentsR = [];
  for (let i = 0; i < audioData[0].length; i += SEGMENT_LENGTH - OVERLAP_LENGTH) {
    segmentsL.push(audioData[0].slice(i, i + SEGMENT_LENGTH));
    segmentsR.push(audioData[1].slice(i, i + SEGMENT_LENGTH));
  }

  const numStems = twoStems ? 2 : 4;
  const processedSegments: [Float32Array, Float32Array][][] = Array(numStems).fill(0).map(() => []);

  for (let i = 0; i < segmentsL.length; i++) {
    const spectrogram = stft([segmentsL[i], segmentsR[i]]);
    const mixTensor = new ort.Tensor('float32', [...segmentsL[i], ...segmentsR[i]], [1, 2, segmentsL[i].length]);
    const feeds = {
      'mix': mixTensor,
      'x': spectrogram,
    };
    const results = await session.run(feeds);
    const out_x = results.out_x as ort.Tensor;
    const out_xt = results.out_xt as ort.Tensor;

    const stemLengthX = out_x.data.length / numStems;
    const stemLengthXt = out_xt.data.length / numStems;

    for (let s = 0; s < numStems; s++) {
      const stem_out_x_data = out_x.data.slice(s * stemLengthX, (s + 1) * stemLengthX);
      const stem_out_x = new ort.Tensor('float32', stem_out_x_data, [1, 4, out_x.dims[2], out_x.dims[3]]);
      const separatedAudio = istft(stem_out_x);
      const timeDomainResidual = out_xt.data.slice(s * stemLengthXt, (s + 1) * stemLengthXt);
      for (let j = 0; j < separatedAudio[0].length; j++) {
        separatedAudio[0][j] += timeDomainResidual[j];
        separatedAudio[1][j] += timeDomainResidual[j + separatedAudio[0].length];
      }
      processedSegments[s].push(separatedAudio);
    }
  }

  // Stitch segments together with cross-fading
  const finalAudios: [Float32Array, Float32Array][] = [];
  for (let s = 0; s < numStems; s++) {
    let finalAudio = processedSegments[s][0];
    for (let i = 1; i < processedSegments[s].length; i++) {
      finalAudio = crossfade(finalAudio, processedSegments[s][i], OVERLAP_LENGTH);
    }
    finalAudios.push(finalAudio);
  }

  const blobs = finalAudios.map(audio => {
    const interleaved = new Float32Array(audio[0].length + audio[1].length);
    for (let i = 0; i < audio[0].length; i++) {
      interleaved[i * 2] = audio[0][i];
      interleaved[i * 2 + 1] = audio[1][i];
    }
    return toWav(interleaved, decodedAudio.sampleRate);
  });

  return blobs;
}
