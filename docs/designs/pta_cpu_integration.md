# PTA on the CPU: a photonic tensor tile in the c930 NPU

**Companions:** [`heterogeneous_devices.md`](heterogeneous_devices.md),
[`pta_gpu_integration.md`](pta_gpu_integration.md).
**Source analysis:** GRX_PTA_Integration.md in this repository's `docs/`.

**Status: DESIGN, mostly built.** The C2 loop interchange is in grx930 (§6), and
so are the S_ACT activation stage, PTM-C, exact at C0, and all six of the
error model's impairments, with C1 closed on its accuracy sweep (§6). PTM-B, the
PTA CSRs and the calibration engine followed, and grxcp reports an analog GEMM
through a device property (§7.1).
[`pta_program_plan.md`](pta_program_plan.md) orders what comes next. This
document fixes what gets built, in what order, and — more importantly — what
each stage is allowed to claim.

**Scope decision, made before anything else.** This program terminates at FPGA
emulation and numerics. There is no photonic PDK, no MPW shuttle, no
mixed-signal tape-out. That is not a reduced version of the photonic project;
it is a different project with a different deliverable, and the difference has
to be stated once, loudly, or every result downstream gets read as a claim
about silicon photonics that it is not. *Still true of this document,
2026-09-22:* the development board does build a photonic chiplet, but it is the
GPU's, and [`board_program_plan.md`](board_program_plan.md) owns it.

What an emulation-only program can honestly produce:

1. **The architecture that photonic constraints force.** A weight-stationary
   analog tile has a weight-programming cost between two and six orders of
   magnitude above its compute cost, depending on the tuning mechanism — a
   thermo-optic phase shifter settles in tens of microseconds against a shot of
   nanoseconds. That single ratio invalidates the loop nest the
   c930 NPU ships today. An electro-optic tile on thin-film lithium niobate,
   which settles in picoseconds, is the check on that claim, and §2.1 runs it:
   with its weights scanned in by the host it still wants the fix; with every
   weight set held at the tile it wants the shipped loop nest back. Its
   lower-drift sibling, thin-film lithium tantalate, is the tile this program
   targets (§4.4). Finding that, fixing it, and measuring the fix is a real
   result, and it is entirely a digital-RTL result.
2. **The numerics.** How much accuracy survives a 4–6 effective-bit analog
   channel with drift, and what digital correction buys it back. Answerable
   against a seeded, bit-deterministic model.
3. **An open emulation framework.** Photonic-accelerator architectural
   simulators are immature and mostly unpublished. A synthesizable, parameterized,
   deterministic tile model with a real error budget, attached to a working SoC,
   does not currently exist in public.

What it cannot produce, and must never be reported as producing: any statement
about photonic device physics, any throughput number for a photonic chip, any
validation of a mesh topology. The model is a *hypothesis about* published
devices. A green run against it proves the digital architecture, exactly the
way `test_npu_c930_model.cc` proves the backend logic and nothing whatsoever
about the register map (see [`heterogeneous_devices.md`](heterogeneous_devices.md) §5).

---

## 1. Why the c930 NPU is the right host

Not for convenience. Because the dataflow already matches.

A photonic matrix-vector multiplier holds its weights in a slow physical
resource — thermo-optic phase shifters, microring resonances, phase-change
cells — and streams activations past them. A weight-stationary systolic array
holds its weights in a PE register and streams activations past them. These
are the same dataflow, arrived at from opposite directions: both put the
reused operand in the resource that is expensive to change.

grx930/c930/rtl/c930_systolic_array.sv already has every port a photonic tile
needs, under names that translate one-for-one:

| c930 systolic array | Photonic tile | Note |
|---|---|---|
| `i_wen` / `i_wrow` / `i_wcol` / `i_wdata` | weight-DAC scan, one element per beat | A real mesh is programmed serially too; the serial load is not an emulation artifact |
| `i_wbank` (write) / `i_bank_sel` (compute) | shadow bank vs. active mesh | Double-buffered weights are how you hide a slow program behind a fast compute |
| `i_act`, one per row | activation DAC → modulator array | |
| `o_ps_out`, one per column | photodetector → TIA → ADC | Optical summation lands on the detector; the column *is* the reduction |
| `i_precision` broadcast | analog mode: bits, integration time | 3 bits wide, five of eight codes used |

So the tile is a module swap, not an architecture. That matters for the first
milestone (§6) and it is the reason this path is cheap.

**One structural mismatch, and it is the interesting one.** The systolic array
is temporally *skewed*: row `r`'s activation fires at cycle `r`
(`(t == r) && (r < kr_reg)` in the core's feed logic) and column `n`'s result
is captured at `t = n + NUM_ROWS + 2`. A photonic MVM is *broadside*: all N
modulators are driven at once, all M detectors integrate at once, one shot,
one latency. Reconciling those two is §4.

---

## 2. What the existing loop nest costs, before photonics enters

This is the finding the rest of the document hangs on, and it is worth stating
in digital terms first because it is true without any photonics at all.

grx930/c930/rtl/c930_npu_core.sv walks `m` outermost, then the N tile, then
the K tile. Its inner sequence per K tile, in steady state, is:

```
  S_PRELOAD   preload_kr * nc cycles   (load tile k+2's weights into the idle bank)
  S_RUN       NUM_ROWS + NUM_COLS + 2  (compute tile k+1)
```

At the 200T configuration — NUM_ROWS = NUM_COLS = 8 — that is **64 cycles of
weight movement per 18 cycles of compute**. Over one `(m, nt)` pass the machine
spends `64·Kt` cycles moving weights and `18·Kt` computing, plus 8 writing:
the array is doing arithmetic **22% of the time**.

**And the existing counter does not show this.** `stall_cnt` increments only in
`S_WLOAD`, and in steady state the weight movement happens in `S_PRELOAD`,
which is not counted. `STALL_CT` therefore reports `64` per `(m, nt)` pass
where the true figure is `64·Kt` — under-reporting weight movement by a factor
of `Kt`, which is 32 at `K = 256`. Extending `stall_cnt` to cover `S_PRELOAD`
is a one-line change and it is a prerequisite for every measurement in this
document, because otherwise phase C2's improvement will appear to come from
nowhere.

Worse, the weights are reloaded per output row. `S_WRITE`'s exit resets
`nt_reg` and `kt_reg` to zero on every `m` increment, so the same B tile is
programmed `M` times. At `MAX_M = 64` that is 64 redundant programmings of
every weight tile.

Digitally this is a 4.5× inefficiency and nobody has minded. Introduce a
weight-programming time `Tw` measured in microseconds and it stops being an
inefficiency and becomes the entire runtime.

### 2.1 The cost model

Let `Tw` be weight program plus settle, `Ts` everything a shot costs that both
loop orders pay — operand feed, shot, ADC conversion — and `Td` one row write
into `c_mem`, the traffic §2.2 counts. With `Kt = ceil(K / NUM_ROWS)`,
`Nt = ceil(N / NUM_COLS)`, and the accumulator restore folded into the write
(§2.3's first step):

| Loop order | Weight programmings | Row writes | Total time |
|---|---|---|---|
| `m` outer (as shipped) | `M · Nt · Kt` | `M · Nt` | `M · Nt · (Kt · (Tw + Ts) + Td)` |
| `(kt, nt)` outer, `m` inner | `Nt · Kt` | `M · Nt · Kt` | `Nt · Kt · (Tw + M · (Ts + Td))` |

The weight term drops by exactly `M`; the write term grows by exactly `Kt`.
The model is checked, not asserted: with the digital array's own constants —
`Tw` = 64 cycles of weight scan, `Ts` = 18 of `S_RUN`, `Td` = 8 — it reproduces
both of §2.3's measured totals to the cycle, 168,448 as shipped and 71,168
interchanged once the unfolded restore's `M · Nt · (Kt − 1) · Td` is added back
([`pta_tw_sweep.py`](pta_tw_sweep.py) asserts it, and computes every derived
figure in this section and §6.2).

**`Tw` = 64 and `Td` = 8 are the full-tile values.** C2's gate measures each term
against the counter that makes it up — `o_stall_count` is `S_WLOAD` plus
`S_ACCLD`, `o_op_count / 64` is `S_RUN`, and the write is the residual — and the
scan walks only the `nc` columns and `kr` rows the tile actually uses
(`c930_npu_core.sv` `S_WLOAD`), the write only the `nc` columns (`S_WRITE`):

```
  Tw = nc · kr + PTA_TW        Td = nc
```

So a GEMM with a ragged `N` tile is *cheaper* than the table predicts — at
`M = 3, N = 12, K = 24` the three terms come to 468 cycles where the flat
constants say 624, out of a 612-cycle GEMM. Summed over tiles they reduce to
`N · K` weight cells and `M · Kt · N` element writes, which is why the form
survives and only the per-tile constants move; at a full tile they are 64 and 8
and the table is exact. `make core_c2` holds all three to equality at six shapes
and 25 `(PTA_TW, PTA_TS)` points each.

For a plausible thermo-optic mesh — `Tw` = 10 µs, `Ts` = 50 ns — and
`M = 64, N = 8, K = 256`, taking `Td` = 0:

- as shipped: 64 · 1 · 32 · 10.05 µs ≈ **20.6 ms**
- interchanged: 32 · (10 µs + 64 · 50 ns) ≈ **0.42 ms**

Roughly 49×, and the gap widens with `M`. **For a thermally tuned tile, the
loop interchange is the photonic integration.** Everything else in this
document is instrumentation for measuring it or numerics for making the result
trustworthy.

**`Ts` does not decide which order wins.** Subtract the two totals and it
cancels. The interchange pays exactly when

```
  Tw  >  Td · M · (Kt − 1) / ((M − 1) · Kt)   ≈ Td      (0.98 · Td at M = 64, K = 256)
```

— when one weight program costs more than one row write, or two until the
restore is folded. The `Tw`-to-`Ts` ratio sets how much the winner wins by;
`Tw` against `Td` sets which order it is.

**Pockels-class tiles.** An electro-optic tile on thin-film lithium niobate
(TFLN) or lithium tantalate (TFLT) is the case that tests this. Its phase
shifters are Pockels modulators — for TFLN, 45 GHz of 3-dB bandwidth from a
20 mm device in the 2018 CMOS-voltage demonstration (Wang et al., *Nature* 562,
101, 2018) — and a single-pole response at that bandwidth settles to half an
8-bit LSB in ln(512) / (2π · 45 GHz) ≈ 22 ps, or 25 ps at TFLT's 40 GHz. The
settle is gone. What is left of `Tw` is whatever delivers the weights, and that
splits the regime in two:

- **Scanned.** The host writes the tile's 64 weights one per beat, as
  `i_wen`/`i_wrow`/`i_wcol` already do (§1). `Tw` is the scan: 64 cycles,
  640 ns at 100 MHz, and 22 ps of settle does not register. This is the digital
  array with its 18-cycle run cut to a one-cycle shot.
- **Resident.** Every weight set the GEMM uses is already at the tile, so a
  program is a bank select — roughly one DAC update, inside the shot's own
  cycle, counted as zero. That takes `Nt · Kt` banks: §8 item 3's multi-bank
  tile.

Priced with the c930 as host at 100 MHz — `Td` = 80 ns, and `Ts` at least one
cycle, because the host presents one operand vector per cycle however short the
shot:

| Tile | `Tw` | `Ts` | As shipped | Interchanged | Faster order |
|---|---|---|---|---|---|
| thermo-optic | 10.6 µs (scan + 10 µs settle) | 50 ns | 21.9 ms | 0.61 ms | interchange, 36× |
| Pockels, scanned | 640 ns (scan) | 10 ns | 1.34 ms | 0.20 ms | interchange, 6.5× |
| Pockels, resident | 0 (sub-cycle) | 10 ns | 25.6 µs | 184 µs | **as shipped, 7.2×** |

The c930's own row write costs the thermal tile some of its 49× and none of the
argument. A scanned Pockels tile still wants the interchange, by an amount the
host sets — 64 cycles of scan against 8 of row write, whatever the modulator
does. A resident one wants the shipped order back: there is no weight cost left
to amortize, only row writes to multiply. Its 128 µs is 123 µs of shots and
5.1 µs of row writes, so it is bound by the host — its feed and its
writes — not by the tile: the review's operand-supply finding
([`pta_tpaqcn_review.md`](pta_tpaqcn_review.md) §7) arriving from the tile
side, and arriving harder than this document first had it.

**`Ts` is three cycles on this host, not one, and the resident row moves most.**
The reasoning above is right — the host presents one operand vector per cycle — but
it undercounts what presenting one costs: a register at the tile's input, a register
at its output, and a register on the start strobe. C2's gate measures a shot at
exactly `PTA_TS + 2`, and that floor is paid `M · Nt · Kt` times in *both* orders. At
`PTA_TS` = 1 the measurement is three cycles a shot, 30 ns:

| Tile | As shipped | Interchanged | Faster order |
|---|---|---|---|
| Pockels, resident | 66.6 µs (was 25.6) | 225 µs (was 184) | **as shipped, 3.4×** (was 7.2×) |

(Folded, as the table above is. Unfolded, as the core is built: 66.6 µs against
384 µs, 5.8×.) The verdict survives and the margin is most of the way back: the
resident tile still wants the shipped order, by 3.4× rather than 7.2×, because a
fixed per-shot cost is a larger share of the smaller total. The scanned and
thermo-optic rows barely move — their `Tw` dominates — so this changes nothing about
the interchange argument and everything about how much headroom the resident point
has.

**It read 2.2× until 2026-09-30, when four of the six cycles were retired.** The
floor was six: the same three registers plus three cycles of hop, because the core
fed the tile on half-rate hop edges and the capture waited for one — which is what
PTM-C needs to emulate a systolic array, and what PTM-B had been borrowing. A
broadside tile is not emulating one, so the hop came out of that path (§4.2). Two
things followed. The resident point got a third of its claimed margin back, and the
shot became *deterministic*: the hop's entry parity used to move it a cycle either
way, and with nothing left to move it every term of the model above is an equality
rather than a band — six shapes by 25 `(PTA_TW, PTA_TS)` points, held exactly.

Step MB built the resident tile and measured both orders at this point:
**8,704** cycles m-outer against **38,432** interchanged, **4.42×** to the shipped
order, which the model now predicts exactly rather than bounding (§6.2). It read
16,896 against 44,608 and 2.64× at the six-cycle floor. The reprice above stands.

**How much of the two is irreducible is no longer an open question in the same
way.** The six were this handshake's cost rather than photonics', and the part that
was really the array's — the hop — is gone. What is left is a register at the tile's
input and one at its output, and those do not go without making the tile
combinational. C4(b) settled that direction: the activation stage's Fmax is what the
board plan's 100 MHz rests on, and the one pipeline cut it took there bought 4 MHz.
So two is the floor unless someone is willing to spend timing on it, and the model
uses two.

What a Pockels tile pays instead of settle is bias drift, and it is where the
two materials part. Lithium niobate modulators drift under a held DC bias: side
by side, a quadrature-biased TFLN modulator's output power fluctuated by 5 dB
over 46 hours, against under 1 dB for thin-film lithium tantalate (Powell et
al., *Opt. Express* 32, 44115, 2024). At this end, accuracy over a long run is
a calibration question (§5.1), not a loop-nest one — and that drift gap is most
of why §4.4 picks lithium tantalate.

[`pta_material_scorecard.py`](pta_material_scorecard.py) puts thermo-optic
silicon, thin-film lithium tantalate and non-volatile barium titanate through
the same model. Resident, every one of them lands on the same 25.6 µs. What
differs is what holding the weights costs — about 25 W of heater power for one
GEMM's 2,048 thermo-optic shifters, under a milliwatt for barium titanate — and
how far they drift. Rewritten per tile, barium titanate's 80 ns switch lands
within 2% of the 78.7 ns break-even. §4.4 turns the comparison into the choice
of material.

### 2.2 What the interchange costs

Accumulator state. Today `acc[0..NUM_COLS-1]` is one output row's running
K-accumulator — `NUM_COLS × ACC_W` = 8 × 48 bits, in flops. With `m`
innermost you need `M` accumulators live at once.

That storage already exists. `c_mem` is `MAX_M * MAX_N` words, declared
`(* ram_style = "block" *)` and already BRAM-mapped, on a device with 357
unused BRAMs. The register accumulator disappears into it.

**The cost is accumulator traffic, and the first estimate here under-counted
it.** Two terms appear that the `m`-outer order does not pay:

- `S_WRITE` currently runs once per `(m, nt)`. With the K accumulation living
  in `c_mem` it runs once per `(m, nt, kt)` — `Kt` times as often.
- Restoring the running sum before each run costs another `nc` cycles per
  `(m, nt, kt)`.

Together those are `2·nc` cycles against 18 cycles of compute per run.

The correctness obligation is the FP16/BF16 path, and it decides the shape of
the fix. FP32 addition is not associative, so accumulating a whole K tile and
then adding it to `c_mem` gives a different answer from threading the running
sum through the array. Keeping `i_ps_in` fed from a restored `acc[]` — rather
than zeroing it and adding afterwards — preserves the addition order exactly,
which is why the restore state exists at all. It buys bit-identical results in
every precision at the price of those `nc` cycles.

### 2.3 The interchange helps the digital array too — measured

Under the shipped loop order the digital array is 22% efficient. Measured on
`c930_npu_core` at `M=64, N=8, K=256`, driving the core's data-plane port
directly (`tb/tb_core_m64.sv`):

| | cycles | weight+accumulator cycles | PE ops |
|---|---|---|---|
| `m` outer, as shipped | 168,448 | 131,072 | 2,359,296 |
| `m` inner, sums restored from C | 71,168 | 17,920 | 2,359,296 |

**2.37× on the shipping NPU, with no photonics involved**, results
bit-identical and `op_count` unchanged to the last operation — the array does
exactly the same arithmetic, just without reloading the same weights 64 times.

These totals, and the asserts in `pta_tw_sweep.py` that check them, are for the
core before grx930's half-rate hop (0afeb6e), which runs `S_RUN` at 64 cycles a
K tile for every precision instead of 18. On that core the same interchanged
GEMM takes 165,375 cycles: compute grows 3.6-fold and the 17,920 cycles of
weight and accumulator movement do not change (program plan §3.3).

The remaining 71,168 splits as 36,864 cycles of compute, 16,384 of result
writeback and 17,920 of weight and accumulator movement, so two further steps
are available and each is separately measurable:

- Fold the accumulator restore into the previous row's `S_WRITE`, whose read
  port is idle — removes 15,872 cycles, giving **3.05×**.
- Fold the writeback into the tail of `S_RUN`, where columns already complete
  one per cycle — removes 16,384 more, giving **4.33×**.

4.33× is the ceiling this loop order allows, not the first step. Quoting it as
the headline before the first step is measured is how a plan starts lying to
itself.

### 2.4 What the DMA costs around the loop nest — per beat, not per GEMM

§2.1 to §2.3 price the core. The DMA's cost sits around them, and F0 recorded it
as three measured constants per level: an initial load, a per-row prefetch, and a
C writeback. They are not constants. Each is a count of AXI beats times a
per-beat cost that `c930_npu_dma.sv`'s state machine fixes, and reading them off
the machine rather than fitting them is what lets the feed be priced at a shape
nobody has run — which is what step F3 has to hand the fabric plan.

| Phase | Cycles a beat | Why |
|---|---|---|
| `P_READ_A`, `P_READ_B` | **2**, plus 2 for the AR | `RS_R` latches the beat, `RS_UNPACK` writes all of it through the wide port |
| PF1's row prefetch | **1** | the same work restructured, `rready` held across the burst |
| `P_WRITE_C`, until 2026-09-30 | **5**, plus 3 | `WS_ADDR`, `WS_DATA`, `WS_PACK`, then `WS_DRIVE` twice — one cycle to raise `m_axi_wvalid` and one for the handshake |
| `P_WRITE_C`, now | **1**, plus 3 and one cycle of fill | `WS_STREAM`: one address yields the whole beat |

A beat is 8 bytes, so C is two INT32 to a beat. On the NPU bench, whose AXI
answers a read the cycle after its AR, this is **exact** — 66, 514 and 1,283
cycles at `M = 64, N = 8, K = 256`, with nothing fitted. On the SoC each is a
floor, and the excess is the DMA arbiter, the crossbar and the L2, which the
state machine does not contain.

**The write burst was five cycles a beat to put 8 bytes on a channel that takes
8 bytes a cycle.** It walked the beat's two words through one read port, a word
at a time, then spent two more cycles driving it. At F0's shape that was 1,283
cycles of an 1,867-cycle feed — 69% of it, and 80% at the SoC's smaller shape.
The cost was the state machine's, not the memory's: `c_mem` is distributed RAM
specifically so that its reads can be asynchronous (the comment at its
declaration says so), and `o_c_rdata` is a combinational read.

So a second asynchronous read one word up, `o_c_rdata_hi = c_mem[i_c_raddr + 1]`,
fills a whole beat from a single address, and `WS_STREAM` replaces all four
states. Advancing that address only on a `W` handshake makes the whole thing a
pipeline that needs no skid buffer: when `wready` drops, the address has not
moved, so the same pair is still on the read port next cycle. Measured on the
NPU bench, same shape and same core, the burst went **1,283 → 260 cycles** — the
model's prediction to the cycle — and the whole GEMM fell by exactly 1,023, the
burst's saving and nothing else.

> Not to be confused with §2.3's writeback. That is `S_WRITE`, the core moving
> its accumulators into `c_mem`, 16,384 cycles at this shape and still foldable
> into `S_RUN`'s tail. This is the DMA moving `c_mem` out to DDR. The two are
> different phases of different units that happen to share a name.

**At one beat a cycle the burst asks the fabric for the whole W channel**, where
at five it never asked for more than a fifth. Whether the crossbar and L2 would
take it was the open question, and F2 settled it: the feed's excess over the
model's floor was +30 cycles before and +33 after, unmoved. Had the write path
throttled, asking for five times the beat rate would have widened that gap. So
those ~30 cycles are burst setup latency, paid once a GEMM, not a per-beat
ceiling — and the floor holds. At the SoC's shape the feed went 333 → 145 cycles
and an EO-res GEMM 721 → 533.

---

## 3. Precision codes and the CSR address space

Two hard constraints found by reading, not assumed.

**`i_precision` has room.** It is `[2:0]` at every level — `o_precision` in
the CSR, `i_precision` in core, array and PE — and codes 0–4 are used
(INT8, INT16, FP16, BF16, INT4). Codes 5, 6, 7 are free, which is enough for
the analog modes proposed in §5.2. No datapath widening.

The catch is the DMA. INT4 is nibble-packed and the cross-GEMM prefetch path
(PF2) was enabled specifically for that mode, so a new precision code is not
free in grx930/c930/rtl/c930_npu_dma.sv — it needs an unpack rule and a
`dims_ok` clause. Budget for it; do not describe it as a three-line change.

**The CSR decode is full; the address space is not.** grx930/c930/rtl/c930_npu_csr.sv
decodes `s_axi_awaddr[5:2]`, sixteen words, and all sixteen codes are assigned
(CTRL, STATUS, DIM_M/N/K, A/B/C_BASE, PREC, CYCLE_LO, DMA_LAST, OP_COUNT,
STALL_CT, DMA_CT, QUEUE_STAT, QUEUE_MAX). There is no spare offset inside the
register file.

Outside it there is plenty. The SoC crossbar decodes the MMIO slave over
`0x4000_0000`–`0x4000_FFFF` — 64 KB — with the UART carved out at
`0x4000_1000`–`0x4000_100F` by an earlier branch in the same decode function.
So widening the CSR's internal decode from `[5:2]` to `[7:2]` — 64 words,
`0x00`–`0xFC` — leaves `0x00`–`0x3C` bit-identical, puts PTA state at
`0x40`–`0xCC`, and **requires no crossbar change at all**.

*Corrected in C4(a), 2026-09-23: not at `0x40`.* The claim about the crossbar
holds. The offset does not: `0x4000_0040`–`0x4000_007F` is **NPU1's CSR window**
on this SoC, decoded in `c930_soc_top.sv` as `w_to_npu1` / `r_to_npu1`. A block
at `0x40` would have been shadowed by the second NPU whenever `ENABLE_NPU1` was
set, and by nothing at all when it was clear — which is the worse half, because
it would have passed every test that had NPU1 off. The block is therefore at
`0x100`, the decode widens to `[9:2]` (256 words, a kilobyte), and inside the
block the layout is
[`pta_chiplet_regmap.md`](pta_chiplet_regmap.md) §4's own, offset by `0x100`: one
driver, the same offsets within the block, a different base per target. Moving
NPU1 instead would have been the tidier map and the more expensive change — its
base is in the driver header, three firmware generators and the dual-NPU tests'
hand-encoded instruction words.

One thing to fix while there. The c930 architecture document's memory map
declares the NPU MMIO region as `0x4000_0000`–`0x4000_001F`, 32 bytes, with
everything above reserved. That is already wrong in two directions: the
crossbar decodes 64 KB, and the same document's own performance-counter table
lists offsets at `0x2C`, `0x30` and `0x34`. The map should be corrected to the
implemented 64 bytes before it is extended to 256, or the extension inherits a
document nobody trusts.

*C4(a):* that document reads 64 bytes today, so the correction happened
somewhere along the way; C4(a) extended it to the kilobyte the decode covers,
added the PTA block's row, and said what the fall-through now aliases.

### 3.1 Proposed PTA register block

| Offset | Name | Access | Description |
|---|---|---|---|
| 0x40 | `PTA_CTRL` | RW | bit0 EN, bit1 CAL_NOW, bit2 CAL_AUTO, bit3 MODEL_RST, bits[6:4] CAL_SCHED, bit7 RESIDENT, bit8 WSKIP, bit9 MORDER (MB), bits[11:10] STAGE_A, PF2_OFF (F2) |
| 0x44 | `PTA_STATUS` | R | bit0 CAL_BUSY, bit1 CAL_VALID, bit2 SAT_STICKY, bit3 DRIFT_ALARM, bits[23:8] last calibration residual |
| 0x48 | `PTA_IMPAIR` | RW | one enable bit per impairment: QUANT, THERMAL, SHOT, DRIFT, XTALK, MZM_NL, PROG_ERR |
| 0x4C | `PTA_BITS` | RW | [3:0] activation bits, [7:4] weight bits, [11:8] ADC bits, [17:12] ADC shift `S`, so `LSB_adc` = 2^S |
| 0x50 | `PTA_SEED` | RW | seed for every noise generator; each reloads from it at a GEMM start (§4.3) |
| 0x54 | `PTA_SIGMA_TH` | RW | thermal/TIA noise σ, Q8.8 in ADC LSB |
| 0x58 | `PTA_SIGMA_SH` | RW | shot-noise coefficient `k`, Q8.8, so σ_shot = k·√\|y\| with σ and y in ADC LSB |
| 0x5C | `PTA_SIGMA_PR` | RW | weight-programming error σ, Q8.8 in weight LSB |
| 0x60 | `PTA_DRIFT` | RW | [15:0] drift step σ, Q8.8 in weight LSB; [31:16] log2 optical shots per step. Defaults to TFLT's fit: σ 55, a step every 2^31 shots (§4.4) |
| 0x64 | `PTA_XTALK` | RW | coupling between neighbouring inputs of a bank, Q0.8 (§4.3) |
| 0x68 | `PTA_TW` | RW | settle after a program's last weight write, in core cycles; 0 is legal (§6.2) |
| 0x6C | `PTA_TS` | RW | shot + ADC latency, in core cycles |
| 0x70 | `PTA_CAL_PER` | RW | calibration period for the periodic scheduler |
| 0x74 | `PTA_CAL_THR` | RW | predicted-error threshold for the drift-predictive scheduler |
| 0x78 | `PTA_CAL_CT` | R | calibrations run |
| 0x7C | `PTA_CAL_CYC` | R | cycles spent calibrating |
| 0x80 | `PTA_SHOT_CT` | R | optical shots issued |
| 0x84 | `PTA_WLOAD_CT` | R | weight-bank programmings |
| 0x88 | `PTA_SAT_CT` | R | ADC saturation events |
| 0x8C | `PTA_ERR_MAX` | R | max \|measured − expected\| from the last calibration |
| 0x90–0xAC | `PTA_GAIN[j]` | RW | per-column gain, Q8.8 |
| 0xB0–0xCC | `PTA_OFFS[j]` | RW | per-column offset, signed |
| 0xD0 | `PTA_DRIFT_MAX` | RW | drift clamp, Q8.8 in weight LSB, defaulting to TFLT's 8,643 (§4.4); the first word past the block, shared with S_ACT's scalars at C4 |

*Built in C4(a), 2026-09-23, with four differences the table did not have.*
**Two counters did not exist.** `PTA_SHOT_CT` and `PTA_WLOAD_CT` are read from
somewhere, and nothing in the core produced them, so C4(a) added both — shots
counted from the strobe the tile sees, which puts a calibration's probe shots in
the total, and programmings counted one per pass through `S_WLOAD`, which is the
quantity `PTA_TW`'s slope multiplies. **`PTA_CTRL` bit 2, CAL_AUTO, reads zero
and does nothing:** `CAL_SCHED` already says whether calibration is automatic,
and two controls for one question is a way to make firmware wrong.
**`PTA_STATUS` gains bit4 BUSY**, as the chiplet's map has it, so one read is a
consistent snapshot, **and bit5 CAL_ERR**, because the c930 has no interrupt
block for `PTA_IRQ_STATUS.ERR` to live in. And **`MODEL_RST` clears the
correction stores with the model**, which is what the calibration document says
it does, so the register file clears its own copies of `PTA_GAIN` and `PTA_OFFS`
with them.

One register has no home: the host trim write port C3(b) added for its parity
gate. A (bank, row, column, value) write needs a pair of registers that no map
has, and C4(a) did not invent them — the port is tied off at the top, and a
driver that wants to restore a saved calibration is what would settle the shape.

*Added in S1, 2026-10-03: the block says what it is.* The register file carries
this block in every build, tile or no tile, and its configuration registers write
and read back the same either way — so nothing a driver could read told the two
apart. Four read-only words now sit at the head of the block, where the chiplet's
map has them ([`pta_chiplet_regmap.md`](pta_chiplet_regmap.md) §2): `PTA_ID` at
`0x100`, a magic and the map's version, and `PTA_CAPS0`–`PTA_CAPS2` at
`0x104`–`0x10C`, the tile's geometry and widths, the impairments the build
implements, and what kind of tile it is. They are driven by the core, from the
same constant its refusal tests, so the word a driver reads and the starts the
core accepts cannot come apart; §7.1 is what reads them.

On the development board this block is not a c930 CSR at all: it is MMIO in the
GPU's BAR, reached over CXL.io
([`board_program_plan.md`](board_program_plan.md), B7). The block is the same;
what changes is who decodes it.

`PTA_CAL_CYC` and `PTA_WLOAD_CT` are not diagnostics. They exist so a reported
GEMM time can be decomposed into compute, weight programming, and calibration.
Without them `CYCLE_LO` folds all three into "compute" and every speedup number
this project produces is unfalsifiable. They are the honesty instrumentation,
and they should be read as the same class of object as
`ci/check_perf.py`'s zero-tolerance baselines.

### 3.2 Calibration must not break the completion contract

grx930/c930/rtl/c930_npu_csr.sv spends fourteen lines of header warning that
polling `DONE` then `BUSY` is invalid for a batch, and that the only correct
test is `QUEUE_STAT` occupancy == 0 **and** `STATUS.BUSY` == 0. Calibration
introduces a third machine state and can silently invalidate that predicate.

The failure, precisely: if calibration blocks dispatch without setting `BUSY`,
then a `CTRL.START` arriving during calibration takes the dispatcher's
`D_IDLE` / `start_requested` / `fifo_empty` branch, which dispatches directly
from the live CSRs — into a tile that is not available. If instead the START
is dropped, occupancy stays 0 and `BUSY` stays 0 and a driver correctly
applying the documented predicate concludes the batch finished.

The fix is minimal and it preserves the predicate exactly. Introduce
`cal_busy` and use it to widen the existing "cannot dispatch now" condition:

```
wire cannot_dispatch = i_busy || cal_busy;
wire do_push = (start_requested && !fifo_full && (cannot_dispatch || !fifo_empty))
            || (pending_start && !pending_pushed && !fifo_full && cannot_dispatch);
```

and gate all three `D_IDLE` dispatch branches (pending, start_requested, drain)
on `!cal_busy`. A START during calibration then goes to the FIFO, occupancy
becomes non-zero, and `occupancy == 0 && busy == 0` correctly reports
not-done. `STATUS.BUSY` keeps its per-command meaning; calibration is visible
only through `PTA_STATUS.CAL_BUSY`.

Getting this wrong reintroduces exactly the queue-drain class of bug the CSR
header documents, so it wants its own regression: START during an in-progress
calibration, three times back to back, occupancy checked at each step.

*Built in C3(b), 2026-09-23*, as written above and with that regression:
`grx930/c930/tb/tb_npu_cal_queue.sv`, `make cal_queue`. Three STARTs during a
calibration queue at occupancy 1, 2 and 3, nothing dispatches into the tile, and
`occupancy == 0 && busy == 0` never reads "finished" with work outstanding.
`CAL_GUARD_ABLATE` drops calibration from the dispatch condition and the bench
fails exactly as described — the first START dispatches into the calibrating
tile and the queue strands. One thing the CPU document did not say: a
calibration between GEMMs must not report BUSY, or the guard is never exercised,
so the core's `o_busy` excludes it and only one that interrupted a GEMM keeps
BUSY set.

*Driven from firmware in C4(a), 2026-09-24.* `grx930/c930/sw/pta_test.c` reads
`CAL_BUSY` set, `BUSY` clear and occupancy 1 after submitting a GEMM through the
driver mid-calibration — the same three facts the bench checks, over MMIO, from a
RISC-V program. One thing firmware cannot do the way a bus master can: write
`CAL_NOW` and a START a few cycles apart. It takes a descriptor's worth of MMIO
writes to reach the START, by which time an uninterrupted calibration may have
finished, and the guard is then not what is being tested. So firmware waits for
`CAL_BUSY` before submitting. A bench that races them is testing a narrower
thing than it looks.

### 3.3 What firmware driving this block has to know

Two things cost C4(a) its firmware half, and neither is in the register table.

**A line the CPU had written was outside the L2's directory — fixed
2026-09-30.** `c930_l2.sv` records a sharer on a read fill, and a write is
write-through with no allocate: the L2 invalidated the sharers it knew of and
dropped its own copy, tag and sharer vector included. But the L1 keeps the written
data, so the directory stopped describing reality — and the NPU DMA's later write
to that line invalidated nobody. The CPU read its own stale value for as long as
the line survived. A driver that cleared C before a GEMM and read C after it
therefore read its own zeros: an impaired GEMM looked right (C all zero) and an
exact one looked wrong (C zero, not K), which is the worse way round. The rule
"firmware must not write a buffer the accelerator writes" lived in two firmwares'
comments for six days.

Of the three candidates above — keep the writer as a sharer, invalidate the
writer's own line, or make the L1 write no-allocate — the first is what was
built, because it is the only one that adds no new hazard. Invalidating the
writer's own line would have raced its own next read against the write-through
still in flight to DDR, and an L1 change reaches past this SoC. The L2's *data*
really is stale after a write-through and must go; its *tag and sharer vector*
must not, so the two validities are now separate: `dir_mem` says the directory
tracks this tag, `valid_mem` says the data is here as well. A read hit needs the
data; a write's directory lookup needs only the tag. A write-through clears the
data, keeps the tag, and records the writer alone. A writer with no L1 to
invalidate — the DMA — gets no entry, so its way stays free.

Keeping the entry opened a second hole, which is worth recording because it is the
same bug one step removed. A read miss checks the data's validity, which a
dir-only entry has cleared, so it would allocate the same tag into another way and
leave the set holding one line twice with its sharers split between the entries; a
later write would invalidate whichever entry its lookup found. So a read miss
reuses a way that already holds its tag, and the install ORs the reader into that
way's sharers rather than replacing them.

Three tests, and each fails without the fix: `tb_l2_coherent` T10 (a line its own
writer still holds is invalidated when another master writes it) and T11 (the
writer's record survives another core refilling the same line), and `make l2_coh`,
a firmware reproducer that poisons C from the CPU, runs a GEMM over it and reads it
back. That last one reports the diagnosis rather than just a failure: its control
(C untouched) and its read-only case both passed while the written case returned
the CPU's own poison, which said the directory worked and only lost the entry on a
write.

One of the bench's own tests had been passing *because* of the bug. T5 asserted
that a write to an untouched line leaves another line's sharers alone, and wrote
`0x30` — but the line is 32 bytes, so `0x30` sits in the same line as the `0x20`
the tests above it read and wrote. It passed only while the write at T3 wiped the
directory entry. It now uses an address in a line nothing has touched, which is
what it always meant.

**The probe amplitude is a bit position with no way to learn its bounds.**
`PTA_CAL_CFG`'s amplitude is a shift, valid only in `[DIN_W - B_a, DIN_W - 2]`,
and nothing in the map reports `DIN_W`. The same value is therefore right on one
build and refused on another: 6 is right for the eight-bit bench tile and refused
by the c930 SoC's sixteen-bit one, which ends the calibration in two cycles with
`CAL_ERR` set and `CAL_CT` unmoved — a silent-looking failure that is in fact
reported, if you read the right bit. Firmware can search for a value the tile
accepts, and `pta_test.c` does, because the refusal is observable and `MODEL_RST`
clears it. It should not have to.
[`pta_chiplet_regmap.md`](pta_chiplet_regmap.md) §4 records it against the map.

*Closed in S1, 2026-10-03.* `PTA_CAPS0` reports `DIN_W`, so the bounds are
`DIN_W - B_a` and `DIN_W - 2` by arithmetic. `pta_test.c` still searches, and its
eighth check holds the answer to the register: the search runs from the top down
and has to stop exactly at `DIN_W - 2`, which it does, at 14 on the SoC's
sixteen-bit tile.

---

## 4. The tile: two variants, and why both exist

### 4.1 PTM-C — the compatibility shim

A module with the port list of `c930_systolic_array`, parameter for parameter,
that absorbs the skew at its own boundary. It is built, as grx930's
`c930/rtl/pta/c930_ptm_c.sv`.

The array's ports carry no start strobe, and PTM-C needs none, because the
array is a fixed transform of its input streams. Since grx930's half-rate hop
(§2.3), every PE register that carries the activation or the partial sum
updates on hop edges, so each PE delays both by two hop windows, and the core
changes `i_act` and `i_ps_in` only on hop edges. With `R = NUM_ROWS`, column
`c`'s output in hop window `i` is the seed from window `i − 2R`, plus each row
`r`'s product with the activation from window `i − 2(R − r) − 2c`, added top
row first. PTM-C keeps each input's history on hop edges and takes exactly
those samples (the de-skew), evaluates each column in one combinational pass
(the shot), and registers the result on the hop edge (the re-skew). It reads
weights and the bank select at the shot, which is exact because the core
writes weights only in `S_WLOAD` and holds the bank through `S_RUN`. Float
columns chain a combinational copy of `c930_fp16_acc` in the cascade's row
order, since IEEE addition does not associate. As built, PTM-C is a simulation
model: a float column is `NUM_ROWS` multiplies and additions in one pass, and
nothing has timed it.

Its purpose is not performance. **With every impairment disabled it must be
bit-identical to the systolic array on the existing self-checking testbench.**
That single property is what makes every later numerical difference
attributable: if the shim is not proven exact first, an accuracy delta observed
in phase C1 could be the error model or could be a de-skew bug, and there is no
experiment that separates them after the fact. C0's gate (§6) says it is.

Zero changes to core, DMA or CSR. `make <bench> PTM_C=1` builds any NPU bench
with the shim in place of `rtl/c930_systolic_array.sv`, into its own build
directory.

### 4.2 PTM-B — the broadside tile

The tile the architecture actually wants: takes a whole K-tile activation
vector, returns a whole column of results after `PTA_TS`. Requires the core's
`S_RUN` to become a shot-and-wait rather than a skewed drain (18 cycles a K
tile before grx930's half-rate hop, 64 after), and it is the variant the §2
loop interchange is written against.

PTM-B is where the speedup lives and PTM-C is where the trust lives. Build
both; keep both; run the numerics on whichever is convenient, since with
identical error parameters they must agree.

**Nothing in this tile waits for a hop.** It did until 2026-09-30, and that was
the whole of the shot's six-cycle floor beyond its three registers: the core fed
the tile on half-rate hop edges and the capture waited for one, because that is what
PTM-C needs to emulate a systolic array and this tile was borrowing the machinery. A
broadside tile is not emulating an array — it reads `i_act` and `i_ps_in` directly,
with no de-skew history — so the hop was never doing anything for it. The core
registers the broadside feed every cycle, the tile's capture and its noise draws
key off the shot itself, and `S_SHOT` is one cycle that raises `o_valid` as it leaves.

The shot is therefore **exactly `PTA_TS + 2`**, two being the register in and the
register out, and *deterministic*: the hop's entry parity used to move it a cycle
either way, which is why C2 first had to gate it as a bound. There is nothing left
to move it, so §2.1's whole cost model is an equality on this tile. One
consequence worth knowing: a shot strobe has to be exactly one cycle now, because
the tile's streams step on it rather than on a hop — the calibration engine's
strobes are gated to one cycle for that reason.

**The calibration engine needs a probe per tile, and now has one.** Its probe was
PTM-C's: `C_SHOT` walked `t` to `2R+2C−1`, pulsed the shot for column `n` at
`t = 2R+2n` and captured it at the next `t`, emulating the staggered readout itself.
A broadside tile answers every column on one hop edge, so the walk read nothing and
the residual came back zero — which is why the benches SKIPped the calibration under
`PTM_B`, and why C3's whole apparatus had never run on the tile the Pockels-class
numbers come from. The broadside probe is four `t` steps instead of `2R+2C`:

| `t` | |
|---|---|
| 0 | the row is presented at the probe amplitude, and the shot is marked |
| 1 | the core's hop-gated activation register takes it |
| 2 | the shot: the tile latches every column on this hop edge |
| 3 | all of them are read off `o_ps_out` and summed |

The row is *held* rather than pulsed at one `t`, because `BROADSIDE` reads `i_act`
directly instead of from the de-skew history and the register would otherwise have
taken a zero back before the shot. At eight repeats on the SoC, `PTA_CAL_CYC` falls
from **14,980 cycles to 3,780** — the probe phase itself is eight times shorter and
the zeroing and the estimator do not shrink — and both tiles report the same
residual, `ERR_FOUND` 2,688 and `ERR_MAX` 5,056.

That agreement is worth reading carefully. A broadside shot draws once per column
where the skewed one drew once per shot, so the noise *realisations* differ by
construction (§4.3's E1 ties every draw to the loop order). What makes the residuals
match is that at eight repeats the noise averages out and what is left is drift and
programming error — per-cell state the probe does not perturb. So this is the two
tiles agreeing about the device, not about the dither, which is the sense in which
§4.2 says they must agree.

### 4.3 The error model

The model in the source analysis — `sum += ($signed(lfsr[3:0]) - 8)`, a
uniform ±8 LSB — is not defensible in a paper and should not be built. The
first-order model that is:

```
  y_j = g_j · Σ_i  (q_w(w_ij) + eps_ij + delta_ij(t)) · q_a(x_i)
      + Σ_i Σ_{i'~i} chi · (q_w(w_i'j) + eps_i'j + delta_i'j(t)) · q_a(x_i)
                                            crosstalk, neighbouring inputs
      + n_th                                            thermal / TIA, sigma_th
      + n_sh(y)                                         shot, sigma = k*sqrt(|y|)
      + o_j
  d_j = sat( round( y_j / LSB_adc ), 2^(B_adc-1) )
```

with `q_a` an activation quantizer at `B_a` bits (plus the MZM's sinusoidal
residual when MZM_NL is enabled), `q_w` a weight quantizer at `B_w` bits,
`eps_ij` a fixed programming error drawn once per weight load,
`delta_ij(t)` a bounded random walk updated every `2^PTA_DRIFT[31:16]` optical
shots and reset by calibration, and `i' ~ i` the inputs either side of `i` in
output `j`'s bank.

**Settled for C1** (2026-09-14). The weight errors act after the DAC, as the
formula now reads: a Pockels weight is a DAC level that the device's error then
moves, and the source analysis's `q_w(w + eps + delta)` would erase any error
smaller than one DAC step. `LSB_adc` is `2^S`, with the shift `S` set per GEMM:
the activation-scaling knob below. The model is integer and covers the integer
precisions only. Its generators reload from `PTA_SEED` at every GEMM start and
draw in the core's loop order — N tile, K tile, output row, column — for the
results the core marks as captured, so a result depends on the seed, the shape
and the operands, and on nothing the DMA's timing can move. grx930's
`c930/doc/pta_error_model_design_note.md` holds the fixed-point contract.

**Drift and crosstalk, settled** (2026-09-15). Drift's clock is optical shots —
one core run, one output row over one K tile — not cycles, which would bring
back the timing dependence above. Drift is device state: it accumulates across
GEMMs until a model reset (`PTA_CTRL.MODEL_RST`, and in C3 a calibration), so a
drifting GEMM also depends on the GEMMs run since, and is clamped at a set
bound. Crosstalk couples neighbouring inputs in the same output's bank: input
`i`'s light also passes the rings of `i − 1` and `i + 1`, so it sees `chi`
times their analog weights, as the formula now reads. The version before
multiplied each neighbour's weight by the neighbour's own input, which is a gain
error, not crosstalk. An input outside the current K tile holds no weight for
its neighbour, as a ring tuned off resonance holds none.

**Shot noise is signal-dependent and that is the whole point.** Modelling
detector noise as a constant additive term — which every casual model does —
removes the one property that drives the architecture: SNR improves toward
full scale, so effective precision depends on where in the dynamic range the
tile is operating, so *activation scaling becomes an architectural knob*
(§5.2). A constant-noise model produces a project with no interesting
questions in it.

Synthesis cost is modest. Gaussian noise from the sum of three or four LFSR
draws (Irwin–Hall) is a standard trick and needs no multiplier. The `√|y|`
term is a leading-zero count plus a four-entry interpolation LUT — c930 already
has the comparator/leading-zero primitives in `c930_cla_comp`. Per-column gain
and offset are one DSP and one adder each.

**Determinism is a hard rule.** No `$random`, no `$urandom`, no
`$urandom_range`, anywhere in the model. Every stochastic quantity comes from
an LFSR seeded by `PTA_SEED`. The reason is not aesthetic: grxcp's rule is that
every conformance test runs on two backends and a divergence blocks
(`AGENTS.md` §4). An analog device with a non-reproducible model makes that
rule unenforceable, and the project quietly loses its ability to distinguish a
model bug from a backend bug. Seeded determinism keeps RTL↔C parity a bitwise
question.

### 4.4 The target material: thin-film lithium tantalate

**Decision.** The tile this program targets is an electro-optic mesh on
thin-film lithium tantalate (TFLT). The Pockels points of the §6.2 sweep stand
for it, and the error model's drift term (§4.3) and the §5.1 calibration
schedulers are tuned to it. Thermo-optic silicon and thin-film lithium niobate
stay in, as stress cases.

**The criterion is holding, not speed.** §2.1 and §5.5 put the design's
destination at resident weights, and once weights are resident every candidate
gives the same GEMM time — 25.6 µs at `M = 64, N = 8, K = 256` with the c930 as
host, bound by its operand feed and row writes, not by the tile. Speed matters
only until a material settles inside a host cycle, after which the host's scan
sets `Tw` (§2.1). What separates the candidates beyond that is what holding a
weight costs: power, drift and precision.
[`pta_material_scorecard.py`](pta_material_scorecard.py) prices each:

| | Thermo-optic Si | TFLN | TFLT | BTO, non-volatile |
|---|---|---|---|---|
| Settles inside a 10 ns host cycle | no: 7.6 µs | yes: 22 ps | yes: 25 ps | no: 80 ns, on the §2.1 break-even |
| Holding one GEMM's 2,048 resident shifters | 25 W of heaters | a DAC-held voltage each | a DAC-held voltage each | 0.57 mW static |
| Drift over the same 46 h test, in 6-bit LSBs | not measured | 11–15 | under 2–4 | "stable", not quantified |
| Weight levels demonstrated | continuous | continuous | continuous | eight |

- **Thermo-optic silicon** fails on both settling and holding. The interchange
  keeps it workable (36×, §2.1), which is why it stays as the loop-order stress
  case — and on a foundry PDK it remains the cheapest physical demonstration.
- **TFLN** has the speed and a commercial product behind it, and the worse
  drift of the two Pockels materials. It stays as the drift stress case for
  §5.1's calibration schedulers.
- **TFLT** keeps TFLN's speed — 40 GHz of 3-dB bandwidth at 1.96 V·cm
  (C. Wang et al., *Nature* 629, 784, 2024) — with a fraction of its drift
  (§2.1), on wafers already made in volume for 5G radio-frequency filters.
- **Non-volatile barium titanate** holds best, at 0.57 mW of static power
  across all 2,048 shifters. But eight levels fall short of the 4–6 effective
  bits the numerics study assumes (§1), and a tiled GEMM rewrites 2,048
  weights per call, an endurance question nothing in hand answers. It is the
  candidate for a mesh that holds a whole layer untiled, not for this tile.

**What it sets.**

- *Timing.* TFLT is Pockels-class: a 40 GHz single-pole response settles in
  25 ps, so the Pockels points of §6.2 apply unchanged. Scanned, the tile still
  wants the interchange (6.5×); with resident banks it wants the shipped order
  (7.2×).
- *Drift.* The error model's `delta_ij(t)` (§4.3) — stepped and timed by
  `PTA_DRIFT` — defaults to a setting fitted to TFLT, with a TFLN setting as
  the stress case. C1 fitted both at the EO-res shot rate, 80 M shots/s, with
  a step every 2^31 shots and σ set so the RMS drift at 46 hours matches the
  material's swing: σ 55 and 200 in Q8.8 weight LSB, clamped at 8,643 and
  31,413. On the D3 network, accuracy holds within half a point for about an
  hour at TFLT's fit and loses about a point in six minutes at TFLN's
  (grx930's `c930/doc/pta_error_model_design_note.md`, §5). The 46-hour
  comparison stays their anchor, not their value; what they size is
  calibration (§5.1).
- *Priorities.* A Pockels weight's cost is set by its DAC and its host, not by
  the material, so the multi-bank tile (§8 item 3) and the host's operand feed
  (§8 item 2) move ahead of further loop-order work.
- *Nonlinearity.* Unchanged by the material: electronic, at the tile boundary,
  as the review concludes — on measured numbers no candidate beats an analog
  optoelectronic neuron ([`pta_tpaqcn_review.md`](pta_tpaqcn_review.md) §4.5).
  The all-optical branch waits on the S_ACT chain experiment (grx930
  `c930/doc/npu_act_stage_design_note.md`, A3), which measures how many
  optical nonlinearities can run between digital resets.

**What would reopen it.**

- A partner or product that needs a platform now: TFLN, the commercial choice,
  with calibration carrying its drift.
- A physical demonstration on the cheapest route: thermo-optic silicon.
- Non-volatile barium titanate at 4–6 bits, with an endurance figure that
  covers a rewrite on every GEMM call.
- A3 finding a long reset interval, which makes the χ(2) platform matter — and
  poled lithium niobate leads there.

**Caveats.** TFLT is the youngest platform in this comparison: modulators,
low-loss waveguides and soliton microcombs are demonstrated, but no
programmable mesh at scale in the sources checked. Neither lithium tantalate
nor lithium niobate is CMOS-monolithic. The integration route to watch is
heterogeneous: TFLT on silicon photonics chips, with modulators past 70 GHz and
no change to the standard silicon photonics process design kit (M. Niels et
al., *Nat. Photonics*, 2025; arXiv:2503.10557).

---

## 5. Ideas worth building that are not in the source analysis

Five. Each is cheap on hardware already owned, and each answers a question the
source document does not ask.

### 5.1 Calibration in the memory shadow

Calibration costs time. Drift costs accuracy. The naive answer is a fixed
period, which is either too often (wasted) or too rare (inaccurate) and is
never right for two different workloads.

Better: calibrate when the tile would be idle anyway. The DMA already stalls
the array while fetching A and B, and the machine already measures it —
`DMA_CT` is a live counter and `DMA_LAST` latches the last GEMM's total. Under
the §2 interchange those stalls get *longer* per weight tile, because a tile now
feeds `M` rows. A calibration that fits inside the PF2 prefetch window is free
in wall-clock terms.

Four schedulers, selected by `PTA_CTRL[6:4]`, so they can be compared rather
than argued about: off, periodic, drift-predictive (extrapolate from the last
two calibration residuals and fire when predicted error crosses
`PTA_CAL_THR`), and shadow (fire only inside a DMA stall, with the predictive
threshold as a backstop). `PTA_CAL_CYC` measures what each actually costs.

*Built in C3(b), 2026-09-23.* `grx930/c930/rtl/pta/c930_pta_cal.sv`, with the
stall the core can see for itself: a row the DMA has not landed yet, which is
`S_AROW`. **One sentence above is wrong and building it is what showed that.**
"Extrapolate from the last two calibration residuals" cannot work: a residual is
what a calibration *leaves*, and one that worked leaves almost nothing, so the
rate it implies is almost zero and the scheduler stops scheduling. The engine
extrapolates what a calibration *found* instead — the widest correction its first
pass had to make, before any of it was applied, published as `PTA_ERR_FOUND` —
and `PTA_ERR_MAX` keeps its meaning as what is left. Two more things the
implementation had to settle: the rule is compared as two products, `E·r ≥
thr·L`, so there is no divider on the tile; and `PTA_CAL_PER` becomes a floor on
the interval for the two predicting modes, because a short interval reads as a
steep rate and the extrapolation runs away without one.
[`pta_chiplet_calibration.md`](pta_chiplet_calibration.md) §5 has the reasoning
and §8 the measurement.

This is the clearest publishable contribution in the CPU path: *calibration
scheduling for analog accelerators, measured against a real memory system
rather than an assumed one.*

### 5.2 Block scaling, borrowed from the GPU

The G100 tensor unit already implements microscaling formats — mxfp8, mxbf8,
mxfp4, nvfp4 — with per-block scale factors carried in a separate metadata
SRAM. Those formats exist to keep a low-precision channel near full scale.

That is exactly, and non-obviously, what an analog tile needs. Shot noise makes
SNR position-dependent in the dynamic range; a block-scaled integer format with
a per-K-tile exponent keeps every shot near the top of the ADC range where the
SNR is best. So the analog precision codes proposed for `i_precision` should be
**block-scaled**, not plain INT: code 5 = 4-bit activations with a per-tile
scale, code 6 = 8-bit with a per-tile scale.

This has a second payoff. The scale factor per tile is exactly the quantity a
compiler can compute statically or a calibration pass can measure, which turns
"pick the operating point" from a hardware problem into a software one — and it
is the same problem the GPU path already has machinery for. One numeric format
across both devices is worth more than either device's local optimum.

### 5.3 Chopper stabilization across the K loop

A GEMM accumulates over `Kt` tiles. Random error grows as `√Kt`; systematic
error — the per-column offset `o_j`, drift bias — grows as `Kt`. After 32 K
tiles the systematic term dominates by 5.7×.

Borrow from analog circuit design: negate the activation encoding on odd K
tiles and negate the ADC result on odd K tiles. Signal adds; a constant offset
cancels exactly over each tile pair. Cost in RTL: two XOR-with-sign stages and
one bit of state. Cost in accuracy: nothing. It does not touch gain error,
which is why per-column gain still needs calibration.

Chopping is textbook in ADCs and, as far as the literature reviewed for this
document goes, unreported as a K-loop technique in tensor accelerators. It is
nearly free to build and it is directly measurable with the drift model on.

### 5.4 Sparse digital residual correction

Analog error is roughly proportional to the magnitude of the terms being
summed, so a small number of large weights carry most of the error. Keep the
top-`k` weights per tile in a digital side path, subtract their analog
contribution and add the exact one.

On the c930 this is unusually cheap, because if PTM-C rather than PTM-B is
instantiated the digital multipliers have not been deleted — PTM-C removes the
PEs' skew, not their arithmetic — so the tile can compute the `k`-term
correction on the same hardware in `k` extra cycles. The experiment is:
sweep `k` from 0 to 8 and measure recovered accuracy per cycle spent. If the
curve is steep at small `k`, mixed analog/digital tensor units are a result; if
flat, that is a negative result worth publishing too.

### 5.5 State the hypothesis that could kill the project

If the `Tw`-to-`Ts` ratio is large enough, the optimal machine is not "a photonic tile inside
a general GEMM engine" — it is a weight-resident inference engine that never
reprograms during a model's execution, with the digital array handling
everything else. That conclusion is *available from this program*: sweep
`PTA_TW` and find the crossover.

The sweep has a second end, and the Pockels-class points of §2.1 reach it. There
the hypothesis inverts: a resident electro-optic tile wants the shipped
`m`-outer order, 7.2× ahead of the interchange, because a bank select leaves no
weight cost to amortize. Weight residency is the destination at both ends, for
opposite reasons — thermal weights are too slow to reprogram, and electro-optic
ones switch fast enough that keeping every set at the tile costs only memory.
The interchange is the right loop nest in between: wherever weights must be
reprogrammed and a program costs more than a row write.

Writing it down as a hypothesis under test, before the sweep, is the
difference between a measurement and a justification. It also determines what
the CPU path should be optimizing for if the crossover lands badly: weight-set
residency and capacity, not GEMM throughput — and at the electro-optic end, the
host's per-shot feed and write path as well.

---

## 6. Phases and exit gates

Each gate is a thing that can fail, and the ablation is named, in the style of
[`heterogeneous_devices.md`](heterogeneous_devices.md) §5.

**C0 — the swap is exact.** PTM-C built, pin-compatible, all impairments off.
*Gate:* the existing self-checking NPU testbench passes with PTM-C substituted
for the systolic array, with zero output differences across all five precision
modes. *Ablation:* flip one de-skew index and confirm the testbench goes red.
Nothing else in this document may start before this gate is green — every later
number depends on it.
*Met in grx930:* built with `PTM_C=1`, `tb_c930_npu` passes, `tb_npu_float_prec`
passes 24/24 across the five precisions, and `tb_npu_feed`'s four
`M=64, N=8, K=256` GEMMs check, with a log — every DMA phase and core state
count — byte-identical to the array's. A lockstep bench, `tb_ptm_c_lockstep`,
drives PTM-C and the array with the same random weights, row enables and input
streams, and finds no difference on any of 12,195 cycles at 8×8 in all five
precisions, or at 4×4 in the integer ones; it also holds the float adder to
`c930_fp16_acc` over 80,196 operand pairs. *Ablation, red:* with row 3's
de-skew one window late, `tb_c930_npu` passes its K = 2 GEMM and stops at the
next, K = 5, and `tb_npu_float_prec` fails 22 of 24, passing only the two with
K = 1. No GEMM whose K tile reaches row 3 survives it.

**C1 — the error model, one impairment at a time.** Quantization, then
thermal, then shot, then programming error, then drift, then crosstalk. Each
behind its `PTA_IMPAIR` bit, each with its own directed test.
*Gate:* (a) an impairment sweep on a small MLP with published accuracy-vs-bits
curves; (b) RTL and the C model agree **bitwise** for a fixed `PTA_SEED`,
driven through the existing NPU DPI wrapper. *Ablation:* corrupt one LFSR tap
and confirm the parity check fails.
*Built in grx930:* all six impairments are in PTM-C, with a C reference,
`c930/sim/pta_tile_model.c`. At all 14 shapes of the core-level Verilator
harness, `M=64, N=8, K=256` included, and at 8- and 16-bit operands, C and the
ADC saturation count agree bitwise with the C reference for each impairment
alone and for all six together. Hand-worked cases pin the quantisers' and the
ADC's rounding, crosstalk's coupling, and drift's semantics: zero after a model
reset, clamped at its bound, unmoved when its step is zero, and zero again
after another reset. Drift's fourteen GEMMs run on one device, since drift
accumulates across them, and a model reset pulsed while the core is busy is
ignored, as it must be. With every impairment clear, C0's benches still pass
and the feed log is still byte-identical to the array's.
*Ablations, red:* one xorshift32 shift changed fails every shape carrying
thermal, shot, programming or drift noise; dropping the quantiser's rounding
term fails both hand-worked quantiser cases and 10 of the 14 quantised shapes;
clearing drift at every GEMM start fails 13 of the 14 drift shapes; and letting
rows outside the K tile couple fails the stale-row case and exactly the three
shapes whose K tiles are partial. Gate (b) runs in that harness, not the DPI
wrapper, until C4 puts the configuration on a CSR (§9, question 3).
*Gate (a), not met at one width:* the D3 network, a 784-100-10 MLP with ReLU on
MNIST, was trained five times at each weight width from 1 to 10 bits, as
Gorsline, Smith and Merkel trained theirs (arXiv:2105.00227) but from a 16-bit
network of the same seed, and run through the C reference at 16-bit operands.
Against their Fig. 3(c), the five-network mean was within 0.5 points at every
width from 4 to 10 bits and within 1.0 at 2 bits, but 0.61 under at 3 bits,
outside the 0.5 fixed before training. The tile's accuracy equalled the digital
network's on 48 of the 50 networks and was one image off on the other two, so
the miss is in the training, against a paper that states neither its quantiser
nor its stopping rule. It is recorded, and C1 closes on it. *Ablation, red:* a
quantiser that truncates fails every width from 2 to 7 bits. *Reported beside
it,* at 8-bit operands and 6-bit weights: 5 activation bits and a 6-bit ADC
each stay within a quarter point of 97.45%, and thermal noise of 1 ADC LSB,
shot noise at 3 photons per ADC LSB, programming error of 4 weight LSB and 10%
crosstalk each cost under half a point; drift's cost is in §4.4.

**C2 — loop interchange and the broadside tile.** The `m`-inner FSM landed
first, on the digital array, ahead of any tile work — see §2.3. PTM-B then
drops into it.
*Gate, met on the digital array:* weight loads drop from `M·Nt·Kt` to `Nt·Kt`
exactly; `op_count` is unchanged to the last operation; results are
bit-identical across every shape in the NPU testbench and at `M=64, K=256` in
`tb/tb_core_m64.sv`, at both 8- and 16-bit operand width.
*FP16/BF16, closed by test rather than construction:* `tb_npu_float_prec`
checks float GEMMs bit-exactly, including running sums carried across K tiles
through C, and passes 24/24 on the interchanged core; the UART GEMM sweep on
the full SoC passes 18/18. Getting there fixed two float bugs that predate the
interchange — stale weights in rows outside a K tile, which IEEE multiplication
turns into NaN, and NPU operand reads served from L2 lines nothing invalidates
— plus a silent-corruption bug the A-row interlock introduced, a core left
waiting after the DMA abandons a GEMM.
*Remaining for the tile:* total cycles matching the §2.1 model, `Td` term
included, at every §6.2 sweep point in the interchanged order — the shipped
order returns with MB — affine in `PTA_TW`, with slope `PTA_WLOAD_CT`; and,
with the DMA counted, the A-row wait and `DMA_CT` that
[`pta_feed_model.py`](pta_feed_model.py) predicted before the tile existed.

**MB — the multi-bank tile.** `Nt · Kt` resident weight banks, and a loop order
selectable at launch that restores the `m`-outer FSM the interchange replaced,
so that EO-res is measured rather than modelled (§8 item 3).
*Gate:* EO-res totals match §2.1 in both orders, with `Tw` set to the RTL's
bank-select cycles, and C is bit-identical between orders; with the DMA
counted, they match the feed model's predictions for both orders.

**C3 — calibration.** Per-column affine correction, calibration FSM,
four schedulers, and the `cal_busy` dispatch guard.
*Gate:* with drift enabled at a stated rate, accuracy recovers to within a
stated margin of the no-drift case, and `PTA_CAL_CYC` shows the shadow
scheduler costing measurably less wall-clock than the periodic one at equal
accuracy. *Ablation:* the START-during-calibration regression from §3.2.
*Met, 2026-09-23.* C3(a) measured the correction on the D3 network — a tile at
chance after 46 hours of TFLN drift comes back to within 0.01 points of the
no-drift case, against the 0.2 the gate allows — and C3(b) built the RTL: the
two correction paths in PTM-C, the engine and its four schedulers in
`c930/rtl/pta/c930_pta_cal.sv`, and the guard. Gates P7 to P9 of grx930's design
note §5, and [`pta_chiplet_calibration.md`](pta_chiplet_calibration.md) §8 has
the numbers. The affine has no estimator: the error model has no per-column
gain or offset error for one to find, so the store is host-written and the
engine's one loop is the cell trim.

**C4 — SoC, firmware, numbers.** CSR decode widening, firmware, the full-SoC
test suite, and a Vivado run on the Arty A7-200T.
*C4(a) done, 2026-09-24, both halves.* The block is at `0x100` for the reason §3
now gives, the two counters it reads had to be built, and the same seven
checks — the decode, the counters against a GEMM's shape, the tile answering an
impairment, a calibration, a START during one, `MODEL_RST`, and the `MZM_NL`
refusal — are made twice: over AXI-Lite in `tb_c930_npu.sv` (`make npu`, both
builds) and by a RISC-V program through the crossbar, the D-cache and the DMA on
the Verilator four-core SoC (`make pta_fw PTM_C=1`, seven of seven in 39,591
cycles).

Getting the second one to run cost three fixes, and none of them was the
register block. The CPU deadlocked: a multiply that finishes into a stalled
pipeline loses its result and restarts, and a store in MEM stalls it for ever, so
a `mulw` two instructions ahead of a `sw` hung the machine at a constant PC —
`grx930/c930/doc/m_extension_result_hold.md`, with a nine-instruction reproducer.
The test cleared C from the CPU and then read back its own zeros (§3.3). And the
probe amplitude it copied from the bench was refused by this tile (§3.3 again).
The first of those is a CPU fix that everything on this SoC needed; the other two
are things a driver author has to know, which is why §3.3 exists. The Vivado
numbers are C4(b) and the §6.2 sweep is C4(c), which waits on MB as the gate
below says. *Board note, 2026-09-22:* on
the development board the same register block is reached as MMIO behind the
GPU's CXL.io ([`board_program_plan.md`](board_program_plan.md), B7 and X4).
Whether the c930 keeps a tile of its own is that plan's §8, question 3.
*Gate:* real utilization and timing, not estimates; the five existing full-SoC
tests still pass; the §6.2 sweep produced at both ends, thermo-optic and
Pockels-class, with EO-res measured on MB's tile rather than modelled.

### 6.1 Does it fit?

The 200T baseline is 78,750 / 134,600 LUTs (58.5%), 27,097 FFs (10.1%), 8 / 365
BRAM, 148 / 740 DSP. Estimated PTA additions:

| Block | LUTs | DSP | BRAM |
|---|---|---|---|
| Quantizers (in + out) | ~1,300 | 0 | 0 |
| Broadside MVM (replaces PE multipliers) | ~0 net | ~0 net | 0 |
| Noise generation, 8 columns | ~2,000 | 8 | 0 |
| Drift, 64 weights | ~2,600 | 0 | 0 |
| Calibration FSM + pattern ROM + LMS update | ~2,000 | 2 | 1 |
| `m`-inner accumulator (reuses `c_mem`) | ~200 | 0 | 0 |
| Widened CSR decode + PTA registers | ~800 | 0 | 0 |
| **Total** | **~9,000** | **~10** | **~1** |

Against roughly 55,850 LUTs, 592 DSPs and 357 BRAMs of headroom. It fits with
room to spare, on hardware already on the desk. Timing is the risk, not area —
the shot path adds a multiply, a square-root approximation and two adds where
the systolic PE had one registered product, and the array feed logic already
carries comments about paths that had to be broken by registration.

**Measured, C4(b), 2026-09-24.** Vivado 2026.1, `xc7a200tfbg484-1`, each module
synthesized, placed and routed out of context against a 10 ns clock, the NPU at
the shape `c930_soc_top` instantiates. grx930's `synth_xilinx/README.md` has the
full table and how to reproduce it.

*The baseline above is not this design.* One NPU alone routes to 56,600 LUTs,
35,066 FFs, 226 DSPs and 3 BRAMs — more FFs and more DSPs than the whole SoC is
credited with (27,097 and 148). Whatever those numbers came from, the headroom
arithmetic built on them does not stand, and the device is 133,800 LUTs by
Vivado's count, not 134,600.

*Three rows of the table, measured:*

| Row | estimated | measured |
|---|---|---|
| Calibration FSM + pattern ROM + LMS update | ~2,000 LUT, 2 DSP, 1 BRAM | **3,785 LUT, 15 DSP, 0 BRAM** |
| Widened CSR decode + PTA registers | ~800 LUT | **1,111 LUT** for the *whole* CSR, PTA part included |
| (S_ACT, priced in grx930's act note) | ~2,000 LUT, 5 DSP, 1 BRAM | **1,701 LUT, 13 DSP, 4 BRAM** |

The engine is 1.9× its LUT estimate and 7.5× its DSP estimate, and its pattern
ROM became logic rather than the BRAM the row expected. The CSR is the one block
inside its estimate *and* inside 100 MHz. The DSP estimates are the consistent
miss: counting multiplies in the arithmetic is not counting DSP48E1s, because a
wide product or a wide variable shift takes more than one.

*The tile's own row is still owed.* `c930_ptm_c` reached Technology Mapping and
was still there an hour later with four Vivado helper processes of a gigabyte
each, and the whole NPU with PTM-C peaked at 6.5 GB against a 5.9 GB VM without
finishing synthesis. Neither is a statement about the design — they want a
bigger machine or `-jobs 1` — but until one of them runs, the largest rows of
this table (quantizers, noise, drift, broadside MVM) are unmeasured.

*Timing is the risk, and this named the wrong one.* The shot path is not what
limits anything measured so far:

| | Fmax at a 10 ns target |
|---|---|
| `c930_npu_top`, systolic array — the **digital baseline** | 58.0 MHz |
| `c930_npu_act` as written | 41.2 MHz |
| `c930_npu_act`, stage 6 shortened | 51.2 MHz |
| `c930_npu_act`, stage 6 split (`ACT_P` 8) | 55.5 MHz |
| `c930_pta_cal` | 76.2 MHz |
| `c930_npu_csr` | meets 100 MHz |

The array build's limit is the FP16 accumulator chain *between* PEs — logic that
predates the PTA and that the -100T run found at the same place. So 100 MHz was
out of reach before any photonic logic existed, and the honest form of C4(b)'s
gate is a named cut, which grx930's act note now carries: stage 6 did three
variable shifts and a clamp against bounds it recomputed every cycle, all in one
cycle, and the counter's accumulate hung off the end of it. Lifting what the
configuration fixes out of that cone cost no latency and no accuracy and bought
41.2 → 51.2 MHz with 12% fewer LUTs, and the rest needed `ACT_P` to grow, which
it now has: stage 6 splits after the multiply, `ACT_P` 7 → 8, gate A2 bitwise
unchanged with the saturation counts exact. Measured: **55.5 MHz**, and the
critical path leaves stage 6 for stage 1's 48 × 32 product — which is where this
plan's own risk row said it would be. The plan was right and stage 6 was simply
ahead of it in the queue, named by no estimate at all. §6.1's shot path has
still not bitten. The split cost 59 flip-flops and nothing else.

There is a floor to chasing this: the digital NPU routes at 58.0 MHz, so at
55.5 MHz S_ACT is within 2.5 MHz of the array's own limit and further work on it
buys little until the FP16 accumulator chain is addressed.

Taking it also settled a gate. A1 — the cycle-count check — failed identically
on the modified and unmodified stage, which looked like a mis-specified bench.
At `ACT_P = 8` three of its six shapes pay exactly `M · Nt · ACT_P` where at 7
they paid 98 of 112, and the failures drop from 13 to 5, all of them one cycle
either way on a ragged last tile. The gate was right; the residue is a real
off-by-one.

One cost the table leaves out: the baseline is the SoC as synthesized, with
`MAX_M` 8 and `MAX_K` 16, and the §6.2 shape needs `MAX_M` 64 and `MAX_K` 256.
A's storage grows 128-fold, `MAX_M · MAX_K` elements in each bank and again in
PF2's staging buffer, and one GEMM's operands take 20 KB of the 64 KB DDR window
the crossbar decodes, so a second operand set does not fit beside the firmware.
F0 ran that shape only on a resized Verilator build (program plan §3.3); C4 has
to size and price the synthesized SoC for it.

### 6.2 The cycle-time honesty note

The FPGA runs the tile at ~100 MHz, 10 ns per cycle. A real photonic shot is
1–5 ns — *sub-cycle* — a thermo-optic weight program is 10 µs to 1 ms, and an
electro-optic one is tens of picoseconds plus whatever delivers the weights. So
the emulation cannot represent absolute photonic throughput at all, and must
not be reported as doing so.

What it represents exactly is the **ratio**. Set `PTA_TS` to its floor and
`PTA_TW` to the tile's settle × `f_fpga` — at 10 µs and 100 MHz, 1,000 cycles —
and the thermal range of that ratio, up to about 10⁵, is reachable by sweeping
one register. The sweep is the experiment; the absolute cycle counts are not a
claim about anything.

**The bottom of the range is not reachable, although this note used to say it
was.** `PTA_TW` counts from a program's last weight write, on top of the core's
own 64-cycle scan, so with `PTA_TS` at its floor the smallest `Tw`-to-`Ts` ratio
a two-bank tile can show is 64, not 1. That floor is not an artifact to design
out. It is the host's cost of delivering weights, and it is exactly what a
scanned Pockels-class tile runs into (§2.1). So the sweep names four points and
sweeps between them:

| Point | Models | `PTA_TW` | `PTA_TS` | `Tw` | As shipped | Interchanged | Faster order |
|---|---|---|---|---|---|---|---|
| TO-1ms | thermo-optic, 1 ms settle | 100,000 | 5 | 100,064 | 205 M | 3.23 M | interchange, 63× |
| TO-10µs | thermo-optic, 10 µs settle | 1,000 | 5 | 1,064 | 2.19 M | 60.7 k | interchange, 36× |
| EO-scan | Pockels-class (TFLT, §4.4), scanned | 0 | 1 | 64 | 134 k | 20.5 k | interchange, 6.5× |
| EO-res | Pockels-class (TFLT, §4.4), resident | 0 | 1 | 0 | 2,560 | 18.4 k | as shipped, 7.2× |

Cycles as §2.1 predicts them at `M = 64, N = 8, K = 256`, `Td` = 8, restore
folded; at 10 ns a cycle, TO-10µs, EO-scan and EO-res are §2.1's table.
Sweeping `PTA_TW` between the points is what checks C2's affine claim, but no
value of it crosses the §2.1 break-even: that sits at 8 cycles, and a two-bank
tile's `Tw` never drops below the scan's 64.

**What the core spends is higher, and C2's gate says by exactly what.** The table
above is the folded model. The core unfolds the restore, and its shot has a fixed
cost the model gives it none of. Measured on the broadside tile at this shape
(grx930 `make core_c2`):

| Point | This table | Measured | Delta | = restore §2.1 unfolds | + shot above `Ts` |
|---|---|---|---|---|---|
| TO-1ms | 3.23 M | 3,248,640 | +19,968 | 15,872 | 4,096 |
| TO-10µs | 60.7 k | 80,640 | +19,968 | 15,872 | 4,096 |
| EO-scan | 20.5 k | 40,448 | +19,968 | 15,872 | 4,096 |

Both differences are the model's, not the core's, and together they account for
the whole gap. The restore is the `M · Nt · (Kt − 1) · Td` §2.1 already says to
add back and §2.3 measures at 15,872 cycles. The shot costs exactly `PTA_TS + 2` —
the register at the tile's input and the register at its output — so **`PTA_TS` = 1
is unreachable, its minimum giving three; `PTA_TS` = 5 is reachable, at
`PTA_TS` = 3.** Like the scan's 64, that is the host's cost rather than an
artifact to design out, and it is reported.

These read 3,254,785 / 86,784 / 46,592 against a floor of six until 2026-09-30,
when the hop came out of the broadside shot (§4.2). The floor's other four cycles
were the array's, not this tile's.

The ratio the sweep exists to measure is unharmed: `PTA_TW`'s slope is still
`Nt · Kt` cycles per unit and a shot's is still `Nt · Kt · M`, and the gate now
holds **every** term to equality rather than the shot to a band. The hop used to
cost precision as well as cycles — its free-running phase shifted a state by a
cycle depending on what ran before it, up to one a shot — and taking it out of
the broadside path removed that too.

**Measured on the SoC (C4(c)).** `make pta_sweep` runs the four points from a
RISC-V program through MMIO: firmware sets `PTA_TW`, `PTA_TS` and MB's `PTA_CTRL`
modes, and reads the counters back the same way. The shape is the SoC's NPU,
`M = 8, N = 12, K = 16` — that build is `MAX_M = 8, MAX_K = 16, MAX_N = 12` and
cannot be asked for this section's `M = 64, N = 8, K = 256` at all, the same gap
§6.1 records about its baseline. What carries over is the points, which are ratios;
the shape they were tabulated at does not.

| Point | Cycles | DMA busy | Weight movement | Programs | DMA/core |
|---|---|---|---|---|---|
| TO-1ms | 402,528 | 402,861 | 400,288 | 4 | 1.00 |
| TO-10µs | 6,528 | 6,861 | 4,288 | 4 | 1.05 |
| EO-scan | 2,528 | 2,861 | 288 | 4 | 1.13 |
| EO-res | 2,337 | 2,670 | 100 | 4 | 1.14 |

C is exact at every point, and the weight-movement column lands on §2.1's
`nc`-exact terms to the cycle: EO-scan's 288 is `N·K + M·(Kt−1)·N` = 192 + 96, and
EO-res's 100 is four bank selects plus the same 96. Resident saves exactly the
scan — 2,528 − 2,337 = 191, one cycle of hop alignment off `N·K` = 192 — which
is 8% of this GEMM. The whole range,
TO-1ms to EO-scan, is 159× at this shape.

**What binds the Pockels-class end here is the tile's own drain, and PTM-B is
what removes it.** `arow_stall_cnt` now reads back on a CSR
(`NPU_REG_AROW_CT`, 0x1E0), and the A-row wait is **zero at every point** — the DMA
keeps this core fed at this shape, which is what track F's F0 already measured on
the hop core. With that settled, §2.1's terms account for the totals exactly:

| Point | Total | Settle | Scan | Restore | Write | Drain | A-row | Model − measured |
|---|---|---|---|---|---|---|---|---|
| TO-1ms | 402,528 | 400,000 | 192 | 96 | 192 | 2,048 | 0 | 0 |
| TO-10µs | 6,528 | 4,000 | 192 | 96 | 192 | 2,048 | 0 | 0 |
| EO-scan | 2,528 | 0 | 192 | 96 | 192 | 2,048 | 0 | 0 |
| EO-res | 2,337 | 0 | ~0 | 96 | 192 | 2,048 | 0 | −3 |

The drain is `2 · 2 · (NUM_ROWS + NUM_COLS)` = 64 cycles a run, 32 runs, because
**this SoC builds PTM-C**: its readout is the array's skewed one, `t` walking
0 … 2R+2C−1 on hop edges. So at EO-scan the drain is **81% of the GEMM**, and at
EO-res **88%** — and the drain is exactly what PTM-B replaces with a shot (§4.2).

Two consequences, and they are the useful part of this step:

- **`PTA_TS` was inert on the SoC, and step SoC-B fixed it.** The `Tw` axis of the
  sweep above is real — the settle is the core's own and the thermo-optic points
  move with it. The `Ts` axis needed PTM-B, and the SoC turned out not to build it
  for one reason: the Verilator flags defined `PTM_C` and not `PTM_B`, so the file
  list carried `c930_ptm_b.sv` while the core still elaborated PTM-C. One define.
  `make pta_sweep PTM_B=1` now runs the sweep on a broadside SoC, and the drain
  becomes a shot:

  | Point | PTM-C | PTM-B | |
  |---|---|---|---|
  | TO-1ms | 402,527 | 400,704 | 1.00× |
  | TO-10µs | 6,528 | 4,704 | 1.39× |
  | EO-scan | 2,528 | 576 | **4.39×** |
  | EO-res | 2,337 | 388 | **6.02×** |

  The whole range, TO-1ms to EO-scan, widens from 159× to **696×** — the drain was
  flooring the cheap end, which is what made the thermal range look narrower than
  it is. And the shot per run, derived from each total by removing §2.1's other
  terms, is 64 flat on PTM-C and `PTA_TS + 2` on PTM-B, which is C2's floor
  measured a second way and through MMIO this time.

  **SoC-B's gate is the slope.** With `PTA_TS` swept at EO-scan's other settings,
  the total moves by `M · Nt · Kt` = 32 cycles a unit — §2.1's shot term, measured
  on the SoC — and it moves by exactly that at every step, the span from
  `PTA_TS` 1 to 16 being 480 cycles against the model's 480. The line is straight
  from `PTA_TS` = 1: it used to bend at the first step, because 1 sat below the
  six-cycle floor, and with the floor at two there is nothing below it.
- **§2.1's sentence about the feed becomes testable on PTM-B, and is not yet
  settled.** §2.1 says a resident tile "is bound by the host — its feed and its
  writes — not by the tile". On the PTM-C SoC it was plainly the tile: the drain was
  81–88% of the GEMM. On the PTM-B SoC at EO-res the core spends **388** cycles —
  96 of shot, 192 of write, 96 of restore — while the DMA is busy **721**, a
  ratio of 1.86. So the fetch now outlasts the arithmetic by nearly two to one,
  and the write alone is half of what the core spends.

  That is not the same as saying the feed binds it, and `S_AROW` says why: it is
  **zero**, so within a GEMM the core never waits for an operand. The DMA's extra
  work sits outside the core's busy window, before the start and after the finish.
  Whether that becomes the binding cost depends on how much of it the PF1/PF2
  prefetch can hide behind the *previous* GEMM's compute — which is a queued-GEMM
  measurement, and is exactly F2's question. What SoC-B provides is the first build
  on which asking it makes sense.

`DMA/core` above one at every point says only that the DMA is busy longer than the
core computes; the two counters overlap, so their quotient is not a share of
anything. With `S_AROW` at zero it means the fetch finishes in the shadow of the
drain, not that the core waits for it.

**Two things C4(c) found, both in code C4(a) wrote:**

- **The DMA's core watchdog made the thermal end unreachable.** It is sized from
  the shape alone — `M·N·K·8 + M·N·64 + 512`, 18,944 cycles here — and knew nothing
  about `PTA_TW`, so TO-1ms's 400,000 cycles of settle read as a hung core and the
  GEMM was aborted before this step could measure it. The bound now adds the settle
  and the shot dilation the registers ask for.
- **`PTA_WLOAD_CT` counted a level, not an event.** `w_n` and `w_r` hold at the
  scan's last cell for the whole settle, so the register read 3,004 programmings at
  TO-10µs where the shape makes four. §2.1 uses it as the quantity `PTA_TW`'s slope
  multiplies, so it now counts the state's exits. That also makes it right under
  MB's resident mode, where the scan is skipped and the select is the programming:
  it read zero before and reads four now.

Three rules hold at the Pockels-class end:

- **EO-res is measured now, in both loop orders.** It needed `Nt · Kt` resident
  banks, which step MB built: the tile takes a `NUM_BANKS` parameter, the core can
  address a bank per (N tile, K tile), and `make core_mb` runs it with 32 of them
  at this shape. A weight program becomes the bank select's own cycle, which is
  what the plan says to count as `Tw`; the §2.1 break-even sits at 8 cycles, so one
  cycle leaves the point in the resident regime. Measured against the same banks:

  | Order | Model | Measured |
  |---|---|---|
  | interchanged | 38,432 | **38,432** |
  | m-outer | 8,704 | **8,704** |

  **The shipped order wins by 4.42×**, and the model predicts both totals exactly
  rather than bounding them: the shot has no hop left in it, so nothing jitters.
  The table above says 7.2×, which assumed `Ts` = 1; at the shot's measured
  floor of two §2.1 gives 4.42× unfolded, which is what the core measures. So
  the verdict §2.1 reached for a resident tile survives being built and most of
  its margin survives with it.

  It read 44,608 against 16,896 and 2.6× until 2026-09-30, when the hop
  came out of the broadside shot (§4.2). A fixed per-shot cost is a larger
  share of `m`-outer's smaller total, so the floor had been masking this point's
  advantage rather than reducing it evenly.

  What resident buys each order differs, and the difference is the whole argument.
  The interchanged order trades a 2,048-cycle scan for a 32-cycle select and keeps
  2,016 cycles of 40,448 — five per cent — because it had already loaded each tile
  exactly once. `m`-outer, which otherwise reloads per output row, is spared `M`
  times that scan. The scan is not free in either case: a GEMM that fills the banks
  pays it, exactly as it always cost, and what the resident point claims is that
  the fill amortises across the GEMMs reusing it — inference with fixed weights.
  `make core_mb` prints the fill's cost beside the measured GEMM rather than
  hiding it.

  Both orders return the same C from the same banks, with the error model off.
  With it on they are **not** expected to agree bitwise: E1 ties each draw to the
  core's loop order (§4.3), so changing the order changes the draw sequence by
  construction. The orders agree about arithmetic, not about noise.
- **`DMA_CT` is part of the result.** A GEMM of a few thousand cycles is no
  longer long beside the DMA fetch of its operands, so the fetch cannot be
  subtracted as overhead at this end. C4(c) measured it: `DMA_CT` exceeds the core's
  own cycle count at every point. That does not yet make the feed the binding cost,
  though — `S_AROW` is zero throughout, so the fetch finishes inside the shadow of
  PTM-C's drain. The rule stands and the test of it waits on a PTM-B SoC build.

  **F2 ran that test on 2026-09-30** (`make pta_feed PTM_B=1`), and two things
  need correcting here. First, `DMA_CT` counts every cycle with `phase != P_IDLE`
  and `P_LAUNCH` is one of those phases, so it is not the fetch — it is the whole
  GEMM, first `AR` to `o_done`, and the fetch is `DMA_CT − CYCLE_LO`. A ratio of
  `DMA_CT` to the core is therefore `1 + feed/core` and can never fall below one,
  which is why "exceeds the core at every point" read as a finding when it was an
  identity. The sweep's harness printed it that way and now prints the feed.

  Second, the feed was 333 cycles at both Pockels points, 46% of an EO-res GEMM,
  and **81% of it was the C write burst** — not the operand fetch at all. §2.4
  rebuilt the burst and the feed fell to 145 cycles, 27% of a GEMM. `S_AROW` is
  still zero in every mode, so PF1 never makes this core wait at this shape, and
  the third of F2's options — staging the whole GEMM before launch — loses by the
  28 cycles it adds and cannot win by removing a wait that does not exist.

  **What binds now is the host, not the feed.** The wall clock is the CPU's, so
  `wall − DMA_CT` is time outside the engine: the submit's MMIO writes and the
  drain's polling. That is 1,091 cycles a GEMM, unchanged by the write burst
  (1,086 before), which is the check that it really is outside. At EO-res it is
  67% of the wall and **2.0× the whole GEMM** — more than the core (388) and the
  feed (145) together. Cutting the feed 56% moved the wall 10%. F3 carries this
  as a property of this SoC's MMIO path, not of any fabric.
- **Dilation is a claim about the host.** Raising `PTA_TS` above its floor to
  stretch a sub-cycle shot is the same as assuming a host that many times
  faster than the FPGA, because the scan, the row write and the fetch keep
  their real cycle counts. That is a legitimate experiment, but a different
  one, and it is labelled as that one.

---

## 7. What this does to GRXCP

Two of this repository's own rules are implicated, and both need an answer
before phase C1 lands, not after.

**"Every sanctioned emulation is reported through a device property"**
(`AGENTS.md` §3). A c930 running a PTA tile is not computing the GEMM the
caller asked for; it is computing a noisy approximation of it. That is exactly
the class of thing `warpShuffleIsEmulated` exists for. It needs a property —
`gemmIsAnalogEmulated`, or better a small struct carrying the effective bits
and the seed — and `grx-smi` should print it in the same "software stand-ins in
effect" section that already exists for this purpose. The program plan settled
the shape (D2): a struct carrying the effective activation, weight and ADC bits
(`PTA_BITS`), the seed (`PTA_SEED`) and the impairment mask (`PTA_IMPAIR`), not
a flag.

**"Every library kernel has a CPU reference and a numerical gate (bitwise or
ULP-bounded); 'close enough' is not a gate"** (`AGENTS.md` §4). An analog
device breaks this as written, and the temptation will be to loosen the rule
into a tolerance, which destroys it.

The resolution that keeps the rule intact is two gates rather than one loose
one:

1. **Bitwise against the model.** The model is deterministic given
   `PTA_SEED`, so `grxblasGemmEx` on a PTA-enabled c930 has an exact expected
   answer and the existing gate applies unchanged. This is the gate that
   catches bugs.
2. **Distributional against fp32.** Separately, and reported rather than
   gated at zero tolerance: error distribution versus the fp32 reference, with
   a stated bound that moves as the error model is tuned. This is the number
   that goes in the paper.

Conflating them produces a gate that is neither. Keeping them apart means a
model change moves gate 2 visibly and leaves gate 1 red until the golden data
is regenerated as a reviewed step — which is precisely how
`ci/check_perf.py` already treats baselines.

*Gate 1 built in S2, 2026-10-03.* `tests/libs/test_grxblas_pta.cpp`, run by name
in `ci/build_mock.sh` so that it cannot skip. The device is grx930's register
model with the reference error model behind it
(`third_party/grx930/pta_tile_model.c`), which is the model grx930 holds its RTL
to, and which `pta_vectors_check` holds this copy of to grx930's frozen vectors.
Eight cases, 556 results, each compared three ways:

- **the device**, through `grxblasGemmEx`, the runtime, the driver and the
  register map;
- **the model, from the device property and nothing else** — the configuration
  and the tile both read out of `grxDeviceProp_t.analogGemm`, which is what
  makes the property's claim to reproduce an answer a tested one (§7.1);
- **the golden data**, `tests/libs/pta_gemm_golden.txt`. The first two are both
  today's vendored model, so they would move together. The file is what makes a
  model change visible.

It goes red four ways, each watched: the property losing a field the answer
depends on, the operands reaching the engine unswapped, one digit of the golden
data edited, and the model itself changed.

**Whose operand is the weight.** The gate had to say, and nothing before it had.
grxBLAS is column-major and the engine row-major, so the NPU path hands the
engine B where it expects A (`cuda_mapping.md` 7.32). On the digital array that
is invisible. On a tile it decides which matrix is programmed and which is shone
through: for `C = A · B`, **A is the weight set** — quantised to the weight bits,
subject to programming error and drift — and **each column of B is one shot**.
That is the natural reading of `Y = W · X` over a batch of column vectors, and it
is an accident of the transpose rather than a decision. The gate pins it: with
only the weight side impaired, the other reading differs in every element.

**To move the golden data:** `test_grxblas_pta --regenerate`, from `tests/libs`,
and the diff in the same change as whatever moved the model. The file is
generated by the model called directly, never from the device's answer, so
regenerating cannot bless a host bug.

*Gate 2 built in S2, 2026-10-03.* `tests/libs/test_grxblas_pta_dist.cpp`, also run
by name. It measures the error of `grxblasGemmEx` on the tile against the fp32
product, which for int8 at this shape is exact, at the board plan's two operating
points.

**The stated bound is a prediction.** The plain way to bound an error is to
measure it once and write down something a little larger. That bound knows
nothing: it moves when somebody re-measures, and it passes a tile whose noise has
been switched off, since less error is under the bound too. So each impairment's
contribution is worked out from the configuration the device reports, the tile's
geometry and four moments of the operands, and the measurement has to land
within 15% of it **above and below**. Per output element, in product units, with
`K_t` the K tiles an output sums over, `S` the ADC shift and `g²` the variance of
the model's Gaussian generator (0.998):

| Part | Predicted error variance |
|---|---|
| Operand quantisation | `k (E[a²]E[δw²] + E[δa²]E[w²] + E[δa²]E[δw²] + 2E[aδa]E[wδw])` |
| ADC quantisation | `K_t · 4^S / 12` |
| Thermal | `K_t (σ_th/256)² 4^S g²` |
| Shot | `K_t (k_shot/256)² 2^S E|y_tile| g²` |
| Programming | `k E[a²] (σ_pr/256)² g²` |
| Crosstalk | `(χ/256)² E[a²] E[w²] ×` neighbour pairs |

The moments come from a calibration set of operands, computed by the test's own
arithmetic and not by the model, and `S` is set on the same set by the rule
grx930's accuracy harness uses: the smallest shift that clips no more than one
K-tile sum in ten thousand. When the error model is tuned the bound moves by
formula, and the formula is in the same file as the gate.

**What it measured.** 128 GEMMs of 12 × 8 × 16 a point, uniform int8, on the
register model's 4 × 4 tile, each part alone and then all at once. The error is a
fraction of the product's RMS:

| | v0 measured | predicted | v1 measured | predicted |
|---|---|---|---|---|
| Quantisers | 6.48% | 6.50% | 3.59% | 3.59% |
| Thermal | 18.63% | 18.61% | 2.35% | 2.33% |
| Shot | 21.62% | 22.36% | 4.95% | 5.02% |
| Programming | 5.38% | 5.43% | 1.34% | 1.36% |
| Crosstalk | 12.44% | 12.51% | 2.39% | 2.41% |
| **All at once** | **32.59%** | 32.78% | **7.06%** | 7.15% |
| As a signal-to-noise ratio | 9.7 dB | | 23.0 dB | |

All twelve are within 3.3% of their predictions. Three things follow.

**GEMM-level error adds; it does not compound.** All five at once is 1.010 of the
root-sum-square of the five alone at version 0 and 0.995 at version 1. The board
plan's finding — parts costing under half a point each and 12.8 together — is
therefore not in the tile's arithmetic on this evidence. It would be in how a
network's accuracy answers to a larger error. That is a hypothesis this makes
cheap to test, not a result: the accuracy runs were on another tile and another
workload.

*Tested, 2026-10-03, and it was neither.* grx930's `sim/pta_mnist.sh budget`
reran the accuracy runs with the noise in one unit. Version 0's rows cost 1.5
points together, which is what they sum to; the 12.8 was X1's joint run carrying
the noise rows to a coarser ADC as the same numbers, four times the noise. That
is the next paragraph's effect at full size. This gate's "version 0" point is
that setting as it was run — four LSB of an 8-bit ADC, where the board plan's
version 0 is one — and its measurements stand as measurements of that.

**An allowance in ADC LSB is not an absolute allowance.** Version 1 quarters the
thermal sigma, from 1 LSB to 0.25. The error falls eightfold, 18.6% to 2.3%,
because version 1's ADC has another bit and the shift the clip rule gives it is
one lower: its LSB is half the size. Every noise figure in §4.3 of the board plan
is in LSB, so each is tied to the ADC beside it.

**Shot noise is the largest part at both versions**, and at version 1 the
quantisers are second. Three photons an LSB is a 13 dB GEMM on its own.

It fails three ways, each watched: the tile ignoring its thermal sigma (the
thermal points measure zero against 18.6% and 2.3%), shot noise applied at twice
its coefficient (ratio 1.93 to 1.97), and the model's quantiser losing its
rounding term (ratio 1.26 to 1.28). The first is the one a ceiling alone would
have passed. It also shows why the parts are measured alone: with thermal off,
version 1's all-at-once point moved from 7.06% to 6.70% and stayed inside its
band.

**What these numbers are not.** They are the register model's tile, which sums
sixteen inputs over four K tiles; the SoC's 8 × 8 tile sums them over two and the
chiplet's geometry is not settled. They are one shape and uniform operands. The
formulas take the tile and the moments as inputs and the measurements do not
transfer. `tests/libs/pta_gemm_distribution.txt` records what was measured so a
move is printed when it happens; it is a record and not a reference, and a point
that differs from it is reported, not failed.

`heterogeneous_devices.md` §6 answers that question: the current device's type
names the engine and the operand types decide whether it is taken, and no
control redirects a call. A PTA c930 sharpens that: the two devices no longer
compute the same function, so automatic selection would silently change a
program's numerics. Current-device-only stops being the conservative default
and becomes the only defensible one.

### 7.1 The property, specified (S0)

D2 settled that it is a struct and not a flag, because a flag says a device is
analog and not *how* analog, and the distributional gate needs the how. S0 is
the shape, and it is a specification only: no code, and S1 is what populates it.

```c
// Every sanctioned emulation is reported through a device property
// (AGENTS.md section 3).  A GEMM on a PTA-enabled c930 is not the GEMM the
// caller asked for -- it is a noisy approximation of it -- so this carries
// enough of the error model to reproduce the answer, not merely to be warned
// about it.
//
// -1 in any field means NOT APPLICABLE, never zero.  Zero activation bits is a
// plausible-looking value and a wrong one; the same convention guards
// grxFuncAttributes.  The signed 64-bit fields exist so that a full 32-bit
// register value and -1 can both be represented.
typedef struct {
  int     gemmIsAnalogEmulated;   // 1: GEMMs on this device run on the PTA tile
  int     tileIsPresent;          // 1: the tile exists, whatever PTA_CTRL.EN says
  int     activationBits;         // PTA_BITS[3:0]
  int     weightBits;             // PTA_BITS[7:4]
  int     adcBits;                // PTA_BITS[11:8]
  int     adcShift;               // PTA_BITS[17:12]; LSB_adc = 2^adcShift
  int64_t seed;                   // PTA_SEED, and what makes gate 1 bitwise
  int64_t impairments;            // PTA_IMPAIR[6:0], the enables in force
  int64_t impairmentsImplemented; // which of those bits this tile actually has
} grxAnalogGemm_t;
```

It hangs off `grxDeviceProp_t` in the honesty-flag block, as
`grxAnalogGemm_t analogGemm;`. The block's existing fields are flat `int`s; this
one is nested because D2 asked for a struct, and because the fields only mean
anything together.

**Why `impairmentsImplemented` is there, and it is not padding.** `PTA_IMPAIR`
defines seven bits — QUANT, THERMAL, SHOT, DRIFT, XTALK, MZM_NL, PROG_ERR — and
the tile implements six. Bit 5, MZM_NL, has no phase in this build, and a START
with it set is *refused* rather than ignored (§4.3). Without a second mask a
caller cannot tell a bit that is off from a bit that cannot be on, and would
read a refused START as a driver bug. Reporting both masks is the honest form,
and `impairments & ~impairmentsImplemented` is exactly the set that will refuse.

**What a c930 without a tile reports.** This is the question S0 was asked, and
the answer is three cases rather than two, because a tile that is present and
disabled is not the same as no tile:

| | `gemmIsAnalogEmulated` | `tileIsPresent` | the rest |
|---|---|---|---|
| No tile in this build | 0 | 0 | `-1` |
| Tile present, `PTA_CTRL.EN` clear | 0 | **1** | `-1` |
| Tile present and enabled | 1 | 1 | populated |

The rest is `-1` in both inactive cases, not the CSR's contents. When `EN` is
clear the registers still read back whatever was last written to them, and those
values describe a model that is not running — reporting them would be
inventing a provenance for a result that does not have one. `tileIsPresent`
exists so that a user asking why their GEMM is not analog can tell "this build
has no tile" from "you did not enable it", which is otherwise a silent
difference.

**The `grx-smi` line.** In the `software stand-ins in effect` section, which
already exists for this purpose, in the 23-column label field the rest of that
section uses (four spaces of indent, then the label padded to 23, so the value
starts at column 28 and a continuation line is 27 spaces):

```
  software stand-ins in effect
    analog GEMM            EMULATED on the PTA tile: a8/w8, ADC 6 bits << 3, seed 0x0000002a
                           impairments QUANT|THERMAL|SHOT|DRIFT|XTALK|PROG_ERR
                           MZM_NL is defined but not implemented; a START with it is refused
                           this device does NOT compute the same function as a digital c930
```

and, in the two inactive cases, one line each:

```
    analog GEMM            native (no PTA tile in this build)
    analog GEMM            native (PTA tile present, PTA_CTRL.EN clear)
```

The last line of the enabled form is there because §7's dispatch rule depends on
it: the two engines no longer compute the same function, which is what makes
current-device-only the only defensible selection rather than merely the
conservative one. A user comparing numbers needs that where they are already
looking.

**What S1 has to do to satisfy this**, so the spec is testable rather than
agreeable: populate every field from the CSRs named above; set the two inactive
cases exactly as tabulated, `-1` and not zero; derive `impairmentsImplemented`
from the build rather than hard-coding seven; print the four lines; and extend
the vendored DPI shim to answer on the same registers so the mock backend
reports the same struct. `AGENTS.md` §3's rule is that every field is sourced or
reported unknown, and `-1` is how this one reports unknown.

**What S0 does not settle.** Whether `grxblasGemmEx` should *refuse* a GEMM when
`impairments & ~impairmentsImplemented` is non-empty, or pass it to the driver
and let the START be refused there. The second is what the hardware does today.
The first is friendlier and duplicates a rule in two places, which is how the
two drift apart. Left to S1, where there will be code to look at.

*Built in S1, 2026-10-03, with four differences from the above.* The struct is in
`include/grx/grx_types.h` as written, and `grxDeviceProp_t` carries it. What moved
is what its fields are read from, and when.

**`PTA_CTRL.EN` is not what makes a GEMM analog.** The table above keys its three
cases on that bit, and in the RTL it goes to the calibration engine and nowhere
else. A build with a tile runs every GEMM on the tile, and the result is inexact
exactly when `PTA_IMPAIR` is non-zero — grx930's firmware gates run impaired GEMMs
with `EN` clear as a matter of course. Built as specified, a tile with `EN` clear
and its impairments on would have been reported native: a noisy GEMM under an
exact label, which is the one direction this property must never be wrong in. The
cases are keyed on `PTA_IMPAIR`.

**Nothing a driver could read told a tile from an array.** "Derive
`impairmentsImplemented` from the build" had nothing to derive it from: the core
knew which impairments it would accept and published the fact nowhere, and
grx930's own firmware found out what it was running on by asking for an
impairment and seeing whether the START was refused. The block now has identity
words (§3.1), and grx930's bench tries every impairment bit on its own and holds
`PTA_CAPS1` to which of them ran.

**There is a fourth case, and it is not "no tile".** A register file that predates
the identity word gives this driver no way to know what is behind it. One that
predates the block does worse: it decodes sixteen words and aliases everything
above them, so `PTA_IMPAIR`'s address reads back `DIM_M`, and a GEMM with four
output rows looks exactly like one with SHOT enabled. So the magic is checked
before anything else is read, and without it both leading fields are `-1`. That
is to be read as "may be analog", not as a zero nobody established.

| | `gemmIsAnalogEmulated` | `tileIsPresent` | `impairmentsImplemented` | the rest |
|---|---|---|---|---|
| No identity word | −1 | −1 | −1 | −1 |
| Identified, nothing built | 0 | 0 | 0 | −1 |
| A tile, `PTA_IMPAIR` clear | 0 | 1 | the mask | −1 |
| A tile, `PTA_IMPAIR` set | 1 | 1 | the mask | populated |

`impairmentsImplemented` is reported wherever the build is known, zero included.
It is a fact about the build, not about a model that may not be running, and the
table above had it at `-1` in both inactive cases. A GPU reports the second row.

**The property has to be read when it is asked for.** Every other field of
`grxDeviceProp_t` is established once, at the first acquire, and this one was
about to be populated the same way. But it describes ordinary read-write
registers, so a tile impaired after the first `grxGetDeviceProperties` would have
gone on being reported native for the life of the process. It is read from the
device on every call. `tests/unit/test_npu_analog_property.cpp` walks one register
model through all four rows in one process, which only works if that is so: with
the read served from the copy made at probe, every section after the first fails.

**The question S0 left: pass it down, and explain it.** `npu_c930_gemm` already
fails on `STATUS.ERROR`, so a START the core refuses reaches the caller as a failed
GEMM with C untouched, and the rule stays in the one place it was. What the driver
adds is the reason. After an error it reads `PTA_IMPAIR` against `PTA_CAPS1` and
says which bits this build cannot model, because "error" alone reads as a driver
fault and the cause is a register somebody else may have written.

The `grx-smi` lines, as built. The two inactive forms name the register that
decides, the unknown form is as loud as the emulated one, and the
not-implemented line is derived from `PTA_CAPS1` rather than written for MZM_NL:

```
    analog GEMM            EMULATED on the PTA tile: a8/w8, ADC 6 bits << 3, seed 0x0000002a
                           impairments QUANT|THERMAL|SHOT|DRIFT|XTALK|PROG_ERR
                           MZM_NL is defined but not implemented; a START with it is refused
                           this device does NOT compute the same function as a digital c930

    analog GEMM            native (no PTA tile in this build)
    analog GEMM            native (PTA tile present, PTA_IMPAIR clear)
    analog GEMM            UNKNOWN: this device's register file has no PTA identity word
                           so whether a GEMM here is exact cannot be read from it
```

**The shim answers as what it is.** grx930's register model computes an exact
product in a C loop, so on this block it reports a build with no tile and refuses
a START with `PTA_IMPAIR` set, as the RTL's digital array does. It does not model
the tile. A shim that took impairments and returned exact results would be the
same fabrication the other way round, and one that returns impaired results needs
the tile model behind it and G0's vector check in this repository's CI. That is
S2's bitwise gate, and it is the first thing S2 has to build.

**What S1 does not settle.** Three things. *The activation stage is not reported.*
S_ACT, with `ACT_CTRL.EN` set, puts every output through a table and optionally
requantises it, so a result returned through `grxblasGemmEx` would not be the
product then either, and nothing here reads that register (`cuda_mapping.md`
7.39). *The snapshot is not atomic*: each field is its own register read, so a
writer racing the reader can produce a mixture. *And the chiplet is a different
reader*: its per-GEMM seed is a function of `PTA_SEED` and a counter
([`pta_chiplet_regmap.md`](pta_chiplet_regmap.md) §4), so the board plan's S4
needs the counter beside the seed.

*Extended in S4, 2026-10-04: the counter, and whose memory.* Two fields, for the
chiplet, which is a device of its own in the table (the board plan's B9).

| Added | From | |
|---|---|---|
| `analogGemm.gemmIndex` | `PTA_GEMM_CT` | The index the next GEMM takes. Its seed is derived from `seed` and this, so `seed` alone reproduces nothing. `-1` on a c930. Reported wherever a tile is present, impaired or not: an exact GEMM takes an index too |
| `parentDevice` | How the chiplet was found | The device whose memory this one's operands are in. `-1` for a GPU and for a c930 |

`grx-smi` says both. Under the device's capabilities:

```
  operands               device 0's memory; this device has none of its own
```

and under the seed, on a chiplet only:

```
    analog GEMM            EMULATED on the PTA tile: a6/w6 of 8, ADC 7 bits << 16, seed 0x0000002a
                           GEMM 12 is next: each runs on a seed derived from that one and its index
```

Its last line reads "this device does NOT compute the product it is asked for",
because a chiplet replaced no digital array to be compared with.

*Extended in S2, 2026-10-03: the property could not do what it was specified to
do.* S0's struct carries "enough of the error model to reproduce the answer", and
its fields are the bit counts, the seed and the impairment mask. That is the
model's shape and none of its size: no sigma, no crosstalk, no drift. A seed
with no sigmas reproduces nothing. Writing gate 1 against the property instead
of against the test's own knowledge of what it had programmed is what showed it,
and the struct now carries the rest:

| Added | From | |
|---|---|---|
| `thermalSigmaQ8`, `shotCoefficientQ8`, `programmingSigmaQ8`, `crosstalkQ8` | `PTA_SIGMA_TH`, `_SH`, `_PR`, `PTA_XTALK` | How much |
| `driftSigmaQ8`, `driftLog2Shots`, `driftClampQ8` | `PTA_DRIFT`, `PTA_DRIFT_MAX` | The drift walk |
| `tileRows`, `tileCols`, `operandBits`, `accumulatorBits` | `PTA_CAPS0` | The tile, which sets the order the noise is drawn in. Reported wherever a tile is present |
| `loopModes`, `calibrationValid` | `PTA_CTRL[9:7]`, `PTA_STATUS.CAL_VALID` | The two states in which the reference model is the wrong model |

**A bit count is a count of something.** `activationBits` 6 is a six-bit
quantiser on the 8-bit bench tile. On the SoC's 16-bit tile the quantiser keeps
the top six of sixteen, an int8 operand sits in the bottom eight, and every one
rounds to zero — C is all zeros, exactly as configured. So the board plan's
five- and six-bit DACs are settings of 13 and 14 on that tile for int8 data, and
`grx-smi` prints the width beside the count and says so when a setting zeroes
the only operand type grxBLAS sends:

```
    analog GEMM            EMULATED on the PTA tile: a13/w14 of 16, ADC 6 bits << 10, seed 0x0000002b
                           impairments QUANT|THERMAL|SHOT|XTALK|PROG_ERR
                           noise: thermal 1.000 LSB, shot k 0.578, programming 4.000 LSB, crosstalk 0.102
                           tile 4 x 4, 16-bit operands, 48-bit sums
                           MZM_NL is defined but not implemented; a START with it is refused
                           this device does NOT compute the same function as a digital c930
```

and, under the impairments line, for a setting of 6 on that tile:

```
                           a6 of 16 keeps the top 6 bits: every int8 activation rounds to zero
```

**What no struct carries.** Drift is device state: with DRIFT enabled the answer
depends on every shot since the last `MODEL_RST`, and the gate reproduces a
drifting GEMM only because it resets the tile first. A calibration's trims are
state of the same kind, and `PTA_CTRL`'s loop-order modes change the order the
noise is drawn in; the reference model holds neither, so both are reported
rather than modelled, and `grx-smi` says when either makes the model the wrong
one for the device.

**And grxcp still cannot configure the tile.** The gate writes the registers the
way another user of the device would, behind the runtime's back, because there
is no grx call that does (`cuda_mapping.md` 7.40).

---

## 8. Proposed but not yet implemented

Recorded so the next reader knows what was considered and deliberately deferred.

1. **An embedded control core inside the tile.** The source analysis suggests
   replacing the calibration FSM with a RISC-V core so calibration policy is
   software. Correct for a product, wrong for this phase: it puts a second
   toolchain and a second binary between a change and a measurement, and the
   calibration algorithms are small. Revisit if §5.1's scheduler comparison
   turns into a search over many policies.
2. **CXL, coherent access, an LSU replacing the DMA.** A large share of the
   source analysis. It is orthogonal to everything measurable here: the c930's
   AXI4 master already feeds the tile faster than a thermally-limited weight
   bank can consume, so coherence changes no result this program can produce.
   That holds at the thermal end of the §6.2 sweep only. At the Pockels-class
   end — where the TFLT target sits (§4.4) — the host's feed is the binding
   cost (§2.1), so this item reopens as soon as those points are reported, with
   their `DMA_CT` as the evidence. It belongs to the GRXIConnect work, not here.
3. **Multiple weight banks beyond two — the exception is built.** §5.5's
   hypothesis may make weight-set capacity the interesting axis, in which case a
   bank-*allocation policy* is the follow-on. That part is still deferred: not
   before the `Tw`-to-`Ts` ratio sweep says so. What is built is the capacity
   itself, because §6.2's EO-res point could not be measured at all without
   `Nt · Kt` banks and TFLT is the target (§4.4). Step MB parameterised the tile's
   banks, gave the core a resident mode and a selectable loop order, and measured
   the point in both (§6.2). A GEMM asking for more tiles than the tile has banks
   is refused rather than aliased.

   **The allocation policy is now measured, and it is the wrong lever**
   ([`pta_bank_policy.py`](pta_bank_policy.py)). Four things came out of pricing
   it on D3's 784-100-10 network over a batch of eight.

   *Within one GEMM there is no question at all.* The interchanged nest visits
   each (N tile, K tile) once and streams every A row through it, so each weight
   set is needed exactly once and every policy loads it exactly once. The banks
   are not a within-GEMM cache; what they buy is residency across GEMMs, which is
   what MB's resident mode with WSKIP is for.

   *At the bank counts that exist, almost no policy matters.* The network needs
   **1,300 weight sets** at the 8×8 tile and MB measured the tile at 32 banks, which
   is 2.5% of it. The best policy — Belady, which is not implementable — saves
   **2.2%** of the scans against LRU. There is nothing to keep. One threshold is
   worth knowing: pinning can do *nothing* until the banks hold the smallest layer
   whole, 26 sets here, below which it is bit-identical to LRU. MB's 32, chosen for
   §6.2's `Nt`×`Kt`, is the first count past that.

   *LRU is nevertheless the worst choice, structurally.* A batch of forward passes
   is a **cyclic** reference stream, and on a cyclic stream LRU evicts precisely
   the set needed next. G1 found the same shape on the GPU for a different reason
   (`pta_gpu_integration.md` §7): below the stream's period, affinity was
   bit-identical to doing nothing. Two tracks, two mechanisms, one conclusion —
   the tile's reference streams are cyclic, and caching cyclic streams does not
   work.

   *The lever is the loop order, and the other axis is the tile's width.* The
   cycles are **95% to 100% weight movement at every §6.2 point**, because a
   64-beat scan is paid to do one shot. Putting the batch *inside* the weight set
   rather than outside it — §2.1's interchange argument one level further out,
   same shots and same arithmetic — cuts the total **6.1× to 8.0×**, against the
   2.2% a replacement policy buys. And the same network needs 1,300 sets at 8×8
   against **15 at 128×64**, where 32 banks hold the whole thing and every policy
   collapses to one scan per set.

   So the item stays deferred, now with a condition rather than a feeling: a
   policy is worth building when the banks approach the reference stream's period,
   around a quarter of it on the numbers above. Until then refusing is right,
   because aliasing would buy nothing measurable.
4. **A second tile.** The grx930 team's notes observe 41.5% LUT headroom is
   "enough for a second NPU tile." Two tiles with independent weight sets is
   how a real machine hides `Tw` completely, and it is the obvious C5. It is
   deferred because a two-tile result is uninterpretable until the one-tile
   loop nest is right.
5. **Crosstalk topology.** The model couples nearest-neighbour inputs within
   each output's bank, which is what a linear microring bank looks like (§4.3).
   An MZI mesh couples along its triangular structure instead, and the two are
   not the same matrix. Since no mesh is being built, the topology is a
   parameter with no ground truth; the model should carry a pluggable coupling
   matrix and the document should keep saying it is a hypothesis.
   *It has since acquired a consequence beyond crosstalk.* A ring bank tells its
   inputs apart by wavelength and sums powers, so it needs a light source of one
   line an input; a mesh sums fields from one coherent line. The hypothesis
   therefore decides what kind of laser the chiplet is fed by, which is the
   board plan's §8, question 8.
   *And the board has taken it as its working topology, 2026-10-05:* the board
   plan's B12, a ring bank on four buses lit by a comb. That is a choice made
   with a price on each alternative ([`pta_source.py`](pta_source.py)) and
   still not a measurement. The coupling this model carries stands as written:
   nearest neighbours within a bank, which on four buses is four chains of 64.
   *And area has since settled half of it, 2026-10-03.* On TFLT a weight that
   is not resonant is as long as a modulator — 1.96 V·cm over its drive
   voltage — and a chiplet-sized tile of those does not exist
   ([`pta_floorplan.py`](pta_floorplan.py); the board plan's §8, question 1).
   So the cell is resonant. Whether inputs are told apart by wavelength, which
   is the part that sets the coupling matrix and the laser, is still open.
6. **`PTA_CTRL.PF2_OFF` — built 2026-10-01, and it settled the question
   against the guess.** Bit 11 turns the cross-GEMM prefetch off without
   touching PF1, which `STAGE_A` cannot do: `P_STAGING` jumps straight to
   `P_LAUNCH` with only row 0 staged, so a core told every row is ready would
   read rows 1..M−1 before anything wrote them, and `STAGE_A` must therefore
   disable both. The bit exists because F2 had priced PF2 at about 22 cycles a
   queued GEMM by subtracting `STAGE_A`'s refund, and that was wrong — it used
   `STAGE_A`'s `DMA_CT` delta (+28) where its wall cost is +12, the rest hiding
   behind the host's ~1,090 cycles of submit and poll.

   Measured directly, PF2 costs **3 cycles** a queued GEMM. Not from the SoC
   harness, whose wall drifts up to 45 cycles with execution history while every
   counter holds, but from `tb_npu_feed.sv`'s phase counters: `done = 4` against
   `done = 1`, `drain_beats = 3`. F0's recorded 145-cycle drain was the old
   write burst's, when PF2 had 1,283 cycles, issued several bursts and left many
   beats in flight; it now issues one `AR` and nearly finishes it. So §2.4's
   change cut PF2's cost to almost nothing by accident, and `PF2_OFF` saves
   nothing worth having.

   What remains open is the opposite question: whether a PF2 that *finished*
   would pay. It cannot today, because it unpacks one element per cycle
   (`PF2_UNPK`) where PF1's path was long ago restructured to a beat a cycle, so
   it fetches 29 of the 288 beats it needs. The same restructuring would let it
   complete inside even a 260-cycle writeback. Nothing has measured whether that
   is worth having, and at 3 cycles of cost there is no urgency to find out.

---

## 9. Open questions

1. **Does the interchange survive real B-tile reuse patterns?** The §2.1 model
   assumes `M` rows all use the same B tile, which holds for a dense GEMM and
   not for a batched or strided one. The DMA's address generation may need a
   second traversal order, and that is not in the C2 estimate.
2. **Where does the activation scale factor come from?** §5.2 makes it a
   software quantity, but nothing in the c930 firmware computes one today. Is
   it static (from the model), measured (a calibration pass), or adaptive (from
   `PTA_SAT_CT`)? The adaptive answer is the most interesting and the one most
   likely to oscillate.
3. **Is bitwise RTL↔C parity actually achievable through the DPI wrapper?**
   The NPU DPI path exists for grxcp backend testing, but nothing currently
   crosses it that is sensitive to bit-level arithmetic ordering. If the
   floating-point accumulator paths cannot be made to agree exactly, gate C1(b)
   has to weaken, and it should weaken deliberately rather than by discovery.
   *Partly answered by C1:* the error model is integer, so no floating-point
   ordering reaches the parity gate, and parity holds bitwise in the core
   harness. The DPI wrapper cannot reach the configuration until C4 maps it
   onto a CSR, so the wrapper half of the question waits for C4.
4. **What is the right small model for the accuracy sweep?** It needs
   published quantization curves to compare against, small enough to run in
   RTL simulation, and dominated by GEMM. A two-layer MLP on MNIST is
   defensible and boring; anything transformer-shaped will not fit the
   `MAX_N = 8` output width without tiling that muddies the measurement.
   *Settled by the program plan (D3):* that MLP, fixed once so that C1, C3 and
   A3 report on the same network. C1 fixed it as 784-100-10 with ReLU, compared
   with Gorsline, Smith and Merkel's Fig. 3(c); C3 and A3 take its five
   networks at 8-bit operands and 6-bit weights.
5. **Which weight drive would a real TFLT tile have?** §2.1 shows the loop nest
   turns on it — scanned wants the interchange, resident wants the shipped
   order — and nothing in an emulation-only program can find out. Until
   something does, the sweep carries both points and claims neither.
