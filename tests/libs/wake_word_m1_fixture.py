#!/usr/bin/env python3
"""Generate the wake-word M1 fixture and its int8 MLP.

M1 is a small int8 MLP on flattened MFCC frames (docs/designs/wake_word_kit.md).
Speech Commands v2 is not in this tree, so this fixture is synthetic: twelve
fixed patterns, four frames of ten bands, with the classifier trained on 480
frames and held to 240 it did not see. It measures the pipeline and the tile,
not speech. It is not a wake-word dataset and no number from it is a speech
accuracy.

    python tests/libs/wake_word_m1_fixture.py

writes tests/libs/wake_word_m1_train.txt (the 480 training frames),
tests/libs/wake_word_m1_fixture.txt (the 240 held-out frames) and
tests/libs/wake_word_m1_model.txt (int8 weights, scales and biases). The
per-layer ADC shifts are fitted on the training frames only, never on the held
out ones. All three files are deterministic: the seed below is the only input.
"""

import hashlib
import math
import os
import random

FEATURES = 40          # 4 frames x 10 bands
CLASSES = 12
TRAIN = 480            # 40 per class
TEST = 240             # 20 per class
H1 = 64
H2 = 32
SEED = 7
NOISE = 0.35
RIDGE = 1e-3
HERE = os.path.dirname(os.path.abspath(__file__))


def relu(v):
    return v if v > 0.0 else 0.0


def argmax(row):
    best = 0
    for i in range(1, len(row)):
        if row[i] > row[best]:
            best = i
    return best


def draw_frames(rnd, centers, count):
    rows = []
    labels = []
    for n in range(count):
        c = n % CLASSES
        row = [centers[c][f] + rnd.gauss(0.0, NOISE) for f in range(FEATURES)]
        row = [max(-1.0, min(1.0, v)) for v in row]
        rows.append(row)
        labels.append(c)
    return rows, labels


def to_int8(rows):
    return [[max(-127, min(127, int(round(v * 127.0)))) for v in row] for row in rows]


def solve(a, b):
    """Solve a x = b for a square list-of-lists, by Gaussian elimination."""
    n = len(a)
    m = len(b[0])
    aug = [list(a[i]) + list(b[i]) for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise SystemExit("singular normal equations")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        p = aug[col][col]
        for k in range(col, n + m):
            aug[col][k] /= p
        for r in range(n):
            if r == col:
                continue
            f = aug[r][col]
            if f == 0.0:
                continue
            for k in range(col, n + m):
                aug[r][k] -= f * aug[col][k]
    return [row[n:] for row in aug]


def main():
    rnd = random.Random(SEED)
    centers = [[rnd.uniform(-1.0, 1.0) for _ in range(FEATURES)] for _ in range(CLASSES)]
    train_x, train_y = draw_frames(rnd, centers, TRAIN)
    test_x, test_y = draw_frames(rnd, centers, TEST)
    train_q = to_int8(train_x)
    test_q = to_int8(test_x)

    lim1 = math.sqrt(6.0 / FEATURES)
    lim2 = math.sqrt(6.0 / H1)
    w1 = [[rnd.uniform(-lim1, lim1) for _ in range(FEATURES)] for _ in range(H1)]
    b1 = [rnd.uniform(-0.1, 0.1) for _ in range(H1)]
    w2 = [[rnd.uniform(-lim2, lim2) for _ in range(H1)] for _ in range(H2)]
    b2 = [rnd.uniform(-0.1, 0.1) for _ in range(H2)]

    def hidden_train():
        a = []
        for x in train_x:
            h1 = [relu(sum(x[p] * w1[i][p] for p in range(FEATURES)) + b1[i]) for i in range(H1)]
            h2 = [relu(sum(h1[i] * w2[j][i] for i in range(H1)) + b2[j]) for j in range(H2)]
            a.append(h2)
        return a

    a = hidden_train()
    aug = [list(row) + [1.0] for row in a]        # bias is the last column
    g = [[sum(aug[n][i] * aug[n][j] for n in range(TRAIN)) for j in range(H2 + 1)]
         for i in range(H2 + 1)]
    for i in range(H2 + 1):
        g[i][i] += RIDGE
    rhs = [[1.0 if train_y[n] == c else 0.0 for c in range(CLASSES)] for n in range(TRAIN)]
    aty = [[sum(aug[n][i] * rhs[n][c] for n in range(TRAIN)) for c in range(CLASSES)]
           for i in range(H2 + 1)]
    w3b = solve(g, aty)                      # (H2 + 1) x CLASSES, bias last
    w3 = [[w3b[i][c] for i in range(H2)] for c in range(CLASSES)]
    b3 = [w3b[H2][c] for c in range(CLASSES)]

    def float_logits(x):
        h1 = [relu(sum(x[p] * w1[i][p] for p in range(FEATURES)) + b1[i]) for i in range(H1)]
        h2 = [relu(sum(h1[i] * w2[j][i] for i in range(H1)) + b2[j]) for j in range(H2)]
        return [sum(h2[i] * w3[c][i] for i in range(H2)) + b3[c] for c in range(CLASSES)]

    float_correct = sum(argmax(float_logits(x)) == y for x, y in zip(test_x, test_y))
    float_train = sum(argmax(float_logits(x)) == y for x, y in zip(train_x, train_y))

    def quantise(w):
        big = max(abs(v) for row in w for v in row)
        if big == 0.0:
            raise SystemExit("all-zero weight matrix")
        s = big / 127.0
        return [[max(-127, min(127, int(round(v / s)))) for v in row] for row in w], s

    w1q, s1 = quantise(w1)
    w2q, s2 = quantise(w2)
    w3q, s3 = quantise(w3)
    d1 = [[v * s1 for v in row] for row in w1q]
    d2 = [[v * s2 for v in row] for row in w2q]
    d3 = [[v * s3 for v in row] for row in w3q]
    input_scale = 1.0 / 127.0

    def int_layers(xq):
        z1 = [sum(w1q[i][p] * xq[p] for p in range(FEATURES)) for i in range(H1)]
        y1 = [z1[i] * (s1 * input_scale) + b1[i] for i in range(H1)]
        return y1

    def hidden_codes(y1, scale1):
        return [max(0, min(127, int(round(relu(v) / scale1)))) for v in y1]

    y1_train = [int_layers(x) for x in train_q]
    scale1 = max(max(relu(v) for v in y) for y in y1_train) / 127.0
    h1_train = [hidden_codes(y, scale1) for y in y1_train]
    y2_train = [[sum(w2q[j][i] * h1_train[n][i] for i in range(H1)) * (s2 * scale1) + b2[j]
                 for j in range(H2)] for n in range(TRAIN)]
    scale2 = max(max(relu(v) for v in y) for y in y2_train) / 127.0
    h2_train = [hidden_codes(y, scale2) for y in y2_train]
    if scale1 <= 0.0 or scale2 <= 0.0:
        raise SystemExit("a hidden layer never fires")

    def int_logits(xq):
        y1 = int_layers(xq)
        h1 = hidden_codes(y1, scale1)
        y2 = [sum(w2q[j][i] * h1[i] for i in range(H1)) * (s2 * scale1) + b2[j]
              for j in range(H2)]
        h2 = hidden_codes(y2, scale2)
        return [sum(w3q[c][i] * h2[i] for i in range(H2)) * (s3 * scale2) + b3[c]
                for c in range(CLASSES)]

    int_correct = sum(argmax(int_logits(x)) == y for x, y in zip(test_q, test_y))

    def fmt(v):
        return "%.9g" % v

    def fmt_row(row):
        return " ".join(fmt(v) for v in row)

    train_hash = hashlib.sha256(
        "\n".join(str(y) + " " + " ".join(str(v) for v in x)
                  for x, y in zip(train_q, train_y)).encode()).hexdigest()

    with open(os.path.join(HERE, "wake_word_m1_train.txt"), "w", newline="\n") as f:
        f.write("# wake-word M1 training frames, version 1. SYNTHETIC, not Speech Commands.\n")
        f.write("# %d frames of 12 classes of random 4 x 10 band patterns. The ADC shift\n"
                % TRAIN)
        f.write("# per layer is fitted on these; the held-out file is not used for that.\n")
        f.write("# Generated by tests/libs/wake_word_m1_fixture.py, seed %d.\n" % SEED)
        f.write("train %d features %d classes %d\n" % (TRAIN, FEATURES, CLASSES))
        for y, row in zip(train_y, train_q):
            f.write("%d %s\n" % (y, " ".join(str(v) for v in row)))

    with open(os.path.join(HERE, "wake_word_m1_fixture.txt"), "w", newline="\n") as f:
        f.write("# wake-word M1 fixture, version 1. SYNTHETIC, not Speech Commands.\n")
        f.write("# 12 classes of random 4 x 10 band patterns; %d held out, %d trained on.\n"
                % (TEST, TRAIN))
        f.write("# Generated by tests/libs/wake_word_m1_fixture.py, seed %d.\n" % SEED)
        f.write("test %d features %d classes %d\n" % (TEST, FEATURES, CLASSES))
        f.write("train_sha256 %s\n" % train_hash)
        for y, row in zip(test_y, test_q):
            f.write("%d %s\n" % (y, " ".join(str(v) for v in row)))

    with open(os.path.join(HERE, "wake_word_m1_model.txt"), "w", newline="\n") as f:
        f.write("# wake-word M1 model, version 1. Int8 MLP %d-%d-%d-%d.\n"
                % (FEATURES, H1, H2, CLASSES))
        f.write("# Generated by tests/libs/wake_word_m1_fixture.py; weights are int8,\n")
        f.write("# scales dequantise them. SYNTHETIC fixture, not Speech Commands.\n")
        f.write("shape %d %d %d %d\n" % (FEATURES, H1, H2, CLASSES))
        f.write("input_scale %s\n" % fmt(input_scale))
        for tag, wq, s, out_s, bias in (("1", w1q, s1, scale1, b1),
                                        ("2", w2q, s2, scale2, b2),
                                        ("3", w3q, s3, 0.0, b3)):
            f.write("l%s m %d k %d w_scale %s out_scale %s\n"
                    % (tag, len(wq), len(wq[0]), fmt(s), fmt(out_s)))
            f.write("l%s bias %s\n" % (tag, fmt_row(bias)))
            for row in wq:
                f.write("l%s w %s\n" % (tag, " ".join(str(v) for v in row)))

    print("train %.2f%%, float test %.2f%%, int8 test %.2f%% (%d/%d)"
          % (100.0 * float_train / TRAIN, 100.0 * float_correct / TEST,
             100.0 * int_correct / TEST, int_correct, TEST))
    print("scales: input %s, w1 %s, h1 %s, w2 %s, h2 %s, w3 %s"
          % (fmt(input_scale), fmt(s1), fmt(scale1), fmt(s2), fmt(scale2), fmt(s3)))


if __name__ == "__main__":
    main()
