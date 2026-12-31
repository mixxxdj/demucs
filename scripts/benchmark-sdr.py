#!/usr/bin/env python

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

SAMPLERATE = 44100
STEMS = ['drums', 'bass', 'other', 'vocals']


def read_stream(path, index):
    command = ['ffmpeg', '-v', 'error', '-i', str(path), '-map', f'0:a:{index}',
               '-f', 'f32le', '-ac', '2', '-ar', str(SAMPLERATE), '-']
    raw = subprocess.run(command, stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).T


def compute_sdr(reference, estimate):
    reference = reference.astype(np.float64)
    noise = ((reference - estimate) ** 2).sum()
    return 10 * np.log10((reference ** 2).sum() / noise)


def main():
    parser = argparse.ArgumentParser(
        description='Compute the SDR of an ONNX model for the MUSDB18 7 second clips')
    parser.add_argument('onnx_model', help='path to the exported ONNX model')
    parser.add_argument('clips', type=Path, help='directory with the .stem.mp4 files')
    parser.add_argument('--provider', default='CPUExecutionProvider',
                        help='ONNX Runtime ExecutionProvider to use')
    parser.add_argument('--min-sdr', type=float, help='fail if the mean SDR is lower')
    args = parser.parse_args()

    clips = sorted(args.clips.glob('*.stem.mp4'))
    if not clips:
        sys.exit(f'No .stem.mp4 files in {args.clips}')

    options = ort.SessionOptions()
    options.enable_cpu_mem_arena = False
    session = ort.InferenceSession(args.onnx_model, options, providers=[args.provider])
    if session.get_providers()[0] != args.provider:
        sys.exit(f'{args.provider} is not available')
    model_input = session.get_inputs()[0]
    segment = model_input.shape[-1]

    scores = []
    for clip in clips:
        mixture = read_stream(clip, 0)
        length = mixture.shape[-1]
        if length > segment:
            sys.exit(f'{clip.name} is longer than one segment ({segment} samples)')
        padded = np.zeros((1, 2, segment), np.float32)
        padded[0, :, :length] = mixture
        output = session.run(None, {model_input.name: padded})[0][0, ..., :length]
        scores.append([compute_sdr(read_stream(clip, i + 1), output[i])
                       for i in range(len(STEMS))])
        print(clip.name, ' '.join(f'{score:.2f}' for score in scores[-1]), flush=True)

    means = np.mean(scores, axis=0)
    print(f'\nMean SDR of {len(clips)} clips with {args.provider}')
    for stem, mean in zip(STEMS, means):
        print(f'{stem:8} {mean:.3f} dB')
    print(f'{"all":8} {means.mean():.3f} dB')
    if args.min_sdr is not None and not means.mean() >= args.min_sdr:
        sys.exit(f'The mean SDR is lower than {args.min_sdr} dB')


if __name__ == '__main__':
    main()
