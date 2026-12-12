#!/usr/bin/env python3
"""Generate the wake-word M2 fixture and its fp16 DS-CNN.

M2 is the DS-CNN topology of the MLPerf Tiny keyword-spotting reference
(docs/designs/wake_word_kit.md): 49 x 10 input, 5x5/64 conv, three
depthwise/pointwise stages and a 12-class head. Speech Commands v2 is not in
this tree, so the frames are synthetic: twelve 49 x 10 patterns, 480 frames to
fit the head and 120 held out. It measures the fp16 pipeline and the TCU, not
speech, and no number from it is a speech accuracy.

The convolutional weights are fixed random draws. Only the 12 x 64 dense head
is fitted (ridge regression on the 64 global-average features of the training
frames), so the held-out frames never choose a weight that is scored on them.

    python tests/libs/wake_word_m2_fixture.py

writes tests/libs/wake_word_m2_train_manifest.txt (the 480 training frames are
generated from seed 11 and are not stored), tests/libs/wake_word_m2_fixture.txt
(120 held-out frames and the training hash) and tests/libs/wake_word_m2_model.txt
(fp32 weights; the test converts them to fp16 at the layer boundaries).
Deterministic: the seed is the only input. Needs numpy.
"""

import hashlib
import os
import numpy as np

H, W = 49, 10
CLASSES = 12
TRAIN = 480
TEST = 120
SEED = 11
# The canonical-row hash of the 480 training frames. The frames are not stored;
# the generator reproduces them from SEED and fails if this hash moves.
TRAIN_SHA = "e7bd7727138513e260eb21a6fd40ae89b54f7a2f507018bf8f187edadbcaf104"
NOISE = 0.10
RIDGE = 1e-3
HERE = os.path.dirname(os.path.abspath(__file__))
FP16 = np.float16


def patterns(rnd):
    """One 49 x 10 pattern per class: a band-limited tone plus a local blob."""
    t = np.arange(H, dtype=np.float32)[:, None]
    b = np.arange(W, dtype=np.float32)[None, :]
    out = []
    for c in range(CLASSES):
        freq = 1.0 + c
        band = c % W
        t0 = (c * 5) % H
        phase = 0.7 * c
        tone = np.sin(2.0 * np.pi * freq * t / H + phase) * \
            np.exp(-((b - band) ** 2) / (2.0 * 1.8 ** 2))
        blob = np.exp(-((t - t0) ** 2) / (2.0 * 3.0 ** 2)
                      - ((b - band) ** 2) / (2.0 * 1.3 ** 2))
        p = 0.8 * tone + 0.9 * blob
        p = p / max(1e-6, np.max(np.abs(p)))
        out.append(p.astype(np.float32))
    return np.stack(out)


def draw(rnd, pats, count):
    x = np.empty((count, H, W), dtype=np.float32)
    y = np.empty(count, dtype=np.int32)
    for n in range(count):
        c = n % CLASSES
        x[n] = pats[c] + rnd.normal(0.0, NOISE, (H, W)).astype(np.float32)
        y[n] = c
    return np.clip(x, -1.0, 1.0), y


def he(rnd, fan_in, shape):
    return rnd.normal(0.0, np.sqrt(2.0 / fan_in), shape).astype(np.float32)


def conv1(x, w):
    n = x.shape[0]
    xp = np.pad(x, ((0, 0), (2, 2), (2, 2)))
    p = np.lib.stride_tricks.sliding_window_view(xp, (5, 5), axis=(1, 2))[:, ::2, ::2]
    return p.reshape(n, 25, 5, 25) @ w


def dw(x, w):
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    p = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(1, 2))
    return np.einsum('nhwckl,klc->nhwc', p, w, optimize=True)


def pool2(x):
    n, h, w, c = x.shape
    h2, w2 = h // 2, w // 2
    return x[:, :h2 * 2, :w2 * 2].reshape(n, h2, 2, w2, 2, c).max(axis=(2, 4))


def relu(x):
    return np.maximum(x, 0.0)


def gap(x):
    return x.mean(axis=(1, 2))


def run(x, p, head=None, half=False):
    """Forward pass. half=True rounds every boundary to fp16 storage."""
    def h16(a):
        return a.astype(FP16).astype(np.float32) if half else a

    def matmul(a, w):
        # The TCU accumulates in fp32; the operands are fp16 in the half path.
        return (a.astype(np.float32) @ h16(w).astype(np.float32)).astype(np.float32)

    x = h16(x)
    a = relu(h16(conv1(x, p['conv1_w']) + p['conv1_b']))
    a = relu(h16(dw(a, p['dw1_w']) + p['dw1_b']))
    a = relu(h16(matmul(a, p['pw1_w']) + p['pw1_b']))
    a = pool2(a)
    a = relu(h16(dw(a, p['dw2_w']) + p['dw2_b']))
    a = relu(h16(matmul(a, p['pw2_w']) + p['pw2_b']))
    a = pool2(a)
    a = relu(h16(dw(a, p['dw3_w']) + p['dw3_b']))
    a = relu(h16(matmul(a, p['pw3_w']) + p['pw3_b']))
    f = h16(gap(a))
    if head is not None:
        logits = matmul(f, head[0]) + head[1]
    else:
        logits = a
    return logits.astype(np.float32), f


def argmax(z):
    return np.argmax(z, axis=1)


def main():
    rnd = np.random.default_rng(SEED)
    pats = patterns(rnd)
    train_x, train_y = draw(rnd, pats, TRAIN)
    test_x, test_y = draw(rnd, pats, TEST)

    p = {
        'conv1_w': he(rnd, 25, (25, 64)),
        'conv1_b': rnd.normal(0.0, 0.05, 64).astype(np.float32),
        'dw1_w': he(rnd, 9, (3, 3, 64)),
        'dw1_b': rnd.normal(0.0, 0.05, 64).astype(np.float32),
        'pw1_w': he(rnd, 64, (64, 64)),
        'pw1_b': rnd.normal(0.0, 0.05, 64).astype(np.float32),
        'dw2_w': he(rnd, 9, (3, 3, 64)),
        'dw2_b': rnd.normal(0.0, 0.05, 64).astype(np.float32),
        'pw2_w': he(rnd, 64, (64, 64)),
        'pw2_b': rnd.normal(0.0, 0.05, 64).astype(np.float32),
        'dw3_w': he(rnd, 9, (3, 3, 64)),
        'dw3_b': rnd.normal(0.0, 0.05, 64).astype(np.float32),
        'pw3_w': he(rnd, 64, (64, 64)),
        'pw3_b': rnd.normal(0.0, 0.05, 64).astype(np.float32),
    }

    # The head is fitted on the 64 global-average features of the training set,
    # in fp32. The held-out frames are not in this solve.
    _, train_f = run(train_x, p, half=False)
    a = np.concatenate([train_f, np.ones((TRAIN, 1), dtype=np.float32)], axis=1)
    g = a.T @ a + RIDGE * np.eye(65, dtype=np.float32)
    y = np.zeros((TRAIN, CLASSES), dtype=np.float32)
    y[np.arange(TRAIN), train_y] = 1.0
    wb = np.linalg.solve(g.astype(np.float64), (a.T @ y).astype(np.float64))
    head = (wb[:64].astype(np.float32), wb[64].astype(np.float32))

    f_train, _ = run(train_x, p, head, half=False)
    f_test, _ = run(test_x, p, head, half=False)
    h_train, _ = run(train_x, p, head, half=True)
    h_test, _ = run(test_x, p, head, half=True)

    float_test = int(np.sum(argmax(f_test) == test_y))
    float_train = int(np.sum(argmax(f_train) == train_y))
    half_test = int(np.sum(argmax(h_test) == test_y))
    half_train = int(np.sum(argmax(h_train) == train_y))
    if float_test < 0.90 * TEST:
        raise SystemExit("float reference only %d/%d; the fixture does not separate"
                         % (float_test, TEST))

    def fmt_row(row):
        return " ".join("%.9g" % float(v) for v in np.ravel(row))

    train_hash = hashlib.sha256()
    for yv, row in zip(train_y, train_x):
        train_hash.update(("%d " % yv + fmt_row(row) + "\n").encode())
    train_hex = train_hash.hexdigest()
    if train_hex != TRAIN_SHA:
        raise SystemExit("training frames changed: hash %s, expected %s; the compact "
                         "manifest would no longer describe the measured frames"
                         % (train_hex, TRAIN_SHA))

    with open(os.path.join(HERE, "wake_word_m2_train_manifest.txt"), "w", newline="\n") as f:
        f.write("# wake-word M2 training-set manifest, version 1. SYNTHETIC, not Speech Commands.\n")
        f.write("# The %d frames are generated from seed %d and are not stored.\n"
                % (TRAIN, SEED))
        f.write("# The hash is over the canonical rows: label and 49 x 10 values,\n")
        f.write("# formatted as the old text file formatted them.\n")
        f.write("train %d h %d w %d classes %d\n" % (TRAIN, H, W, CLASSES))
        f.write("train_sha256 %s\n" % train_hex)
        f.write("generator tests/libs/wake_word_m2_fixture.py seed %d\n" % SEED)

    with open(os.path.join(HERE, "wake_word_m2_fixture.txt"), "w", newline="\n") as f:
        f.write("# wake-word M2 fixture, version 1. SYNTHETIC, not Speech Commands.\n")
        f.write("# 12 classes of 49 x 10 patterns; %d held out, %d trained on.\n"
                % (TEST, TRAIN))
        f.write("# Generated by tests/libs/wake_word_m2_fixture.py, seed %d.\n" % SEED)
        f.write("test %d h %d w %d classes %d\n" % (TEST, H, W, CLASSES))
        f.write("train_sha256 %s\n" % train_hex)
        for yv, row in zip(test_y, test_x):
            f.write("%d %s\n" % (yv, fmt_row(row)))

    names = [
        ('conv1_w', 64, 25), ('conv1_b', 1, 64),
        ('dw1_w', 64, 9), ('dw1_b', 1, 64),
        ('pw1_w', 64, 64), ('pw1_b', 1, 64),
        ('dw2_w', 64, 9), ('dw2_b', 1, 64),
        ('pw2_w', 64, 64), ('pw2_b', 1, 64),
        ('dw3_w', 64, 9), ('dw3_b', 1, 64),
        ('pw3_w', 64, 64), ('pw3_b', 1, 64),
        ('dense_w', 12, 64), ('dense_b', 1, 12),
    ]
    with open(os.path.join(HERE, "wake_word_m2_model.txt"), "w", newline="\n") as f:
        f.write("# wake-word M2 model, version 1. fp16 DS-CNN 49x10-64x3-12.\n")
        f.write("# Generated by tests/libs/wake_word_m2_fixture.py; floats are the\n")
        f.write("# values the test rounds to fp16 at each layer boundary. SYNTHETIC\n")
        f.write("# fixture, not Speech Commands. Convolutional weights are fixed\n")
        f.write("# random draws; only the dense head is fitted, on the training frames.\n")
        f.write("input %d %d\nclasses %d\n" % (H, W, CLASSES))
        # The file is output-major for every GEMM operand: (out, in). The
        # forward pass above holds the other orientation (in, out), and the
        # depthwise tensor is (kh, kw, c) as the kernel reads it.
        def written(name):
            if name == 'dense_w':
                return head[0].T
            if name == 'dense_b':
                return head[1]
            if name in ('conv1_w', 'pw1_w', 'pw2_w', 'pw3_w'):
                return p[name].T
            return p[name]

        for name, rows, cols in names:
            f.write("%s %d %d\n" % (name, rows, cols))
            f.write(fmt_row(written(name)) + "\n")

    print("train float %.2f%%, test float %.2f%% (%d/%d), test fp16 %.2f%% (%d/%d)"
          % (100.0 * float_train / TRAIN, 100.0 * float_test / TEST, float_test, TEST,
             100.0 * half_test / TEST, half_test, TEST))
    print("weights: %d values" % sum(p[k].size for k in p)
          + " plus dense %d" % (head[0].size + head[1].size))


if __name__ == "__main__":
    main()
