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
    delta = 1e-7
    reference = reference.astype(np.float64)
    signal = (reference ** 2).sum() + delta
    noise = ((reference - estimate) ** 2).sum() + delta
    return 10 * np.log10(signal / noise)


def main():
    parser = argparse.ArgumentParser(
        description='Compute the SDR of an ONNX model for the MUSDB18 7 second clips')
    parser.add_argument('onnx_model', help='path to the exported ONNX model')
    parser.add_argument('clips', type=Path, help='directory with the .stem.mp4 files')
    parser.add_argument('--provider', default='CPUExecutionProvider',
                        help='ONNX Runtime ExecutionProvider to use')
    for name in STEMS + ['all']:
        parser.add_argument(f'--min-{name}', type=float, metavar='SDR',
                            help=f'fail if the mean SDR of {name} is lower')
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

    means = dict(zip(STEMS, np.mean(scores, axis=0)))
    means['all'] = np.mean(scores)
    failed = []
    print(f'\nMean SDR of {len(clips)} clips with {args.provider}')
    for name, mean in means.items():
        limit = getattr(args, f'min_{name}')
        print(f'{name:8} {mean:.3f} dB' + (f' (min {limit})' if limit is not None else ''))
        if limit is not None and not mean >= limit:
            failed.append(name)
    if failed:
        sys.exit(f'The mean SDR is too low: {", ".join(failed)}')


if __name__ == '__main__':
    main()
