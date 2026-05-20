# entropy.py — serialisation and lossless compression

import pickle
import zlib


def compress(frames, qf, gop):
    data = pickle.dumps({'frames': frames, 'qf': qf, 'gop': gop})
    return zlib.compress(data, level=9)


def decompress(raw):
    data = pickle.loads(zlib.decompress(raw))
    return data['frames'], data['qf'], data['gop']


def save(compressed, path):
    with open(path, 'wb') as f:
        f.write(compressed)


def load(path):
    with open(path, 'rb') as f:
        return f.read()