#!/usr/bin/env python

import argparse
import sys

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch

from demucs.pretrained import get_model


def main():
    parser = argparse.ArgumentParser(
        description='Compare the stems of an ONNX model with the original PyTorch model')
    parser.add_argument('onnx_model', help='path to the exported ONNX model')
    parser.add_argument('audio', help='audio file with the sample rate of the model')
    parser.add_argument('--name', default='htdemucs', help='name of the PyTorch model')
    parser.add_argument('--provider', default='CPUExecutionProvider',
                        help='ONNX Runtime ExecutionProvider to test')
    parser.add_argument('--max-diff', type=float, default=1e-3,
                        help='largest allowed difference of a single sample')
    args = parser.parse_args()

    model = get_model(args.name).models[0].eval()
    sources = model.sources
    segment = int(model.segment * model.samplerate)

    audio, samplerate = sf.read(args.audio, dtype='float32', always_2d=True)
    if samplerate != model.samplerate:
        sys.exit(f'{args.audio} has {samplerate} Hz, expected {model.samplerate} Hz')
    if len(audio) < segment:
        sys.exit(f'{args.audio} is shorter than one segment ({segment} samples)')
    chunks = [np.ascontiguousarray(audio[start:start + segment].T[None])
              for start in range(0, len(audio) - segment + 1, segment)]

    with torch.no_grad():
        expected = np.concatenate([model(torch.from_numpy(c)).numpy() for c in chunks])
    del model

    session = ort.InferenceSession(args.onnx_model, providers=[args.provider])
    if session.get_providers()[0] != args.provider:
        sys.exit(f'{args.provider} is not available')
    input_name = session.get_inputs()[0].name
    actual = np.concatenate([session.run(None, {input_name: c})[0] for c in chunks])

    if actual.shape != expected.shape:
        sys.exit(f'Shape is {actual.shape}, expected {expected.shape}')

    print(f'{args.provider}, {len(chunks)} segments of {segment} samples')
    failed = False
    for i, source in enumerate(sources):
        diff = np.abs(actual[:, i] - expected[:, i]).max()
        ok = bool(diff <= args.max_diff)
        failed |= not ok
        print(f'{source:8} max diff {diff:.2e} {"OK" if ok else "FAILED"}')
    sys.exit(int(failed))


if __name__ == '__main__':
    main()
