// grx-smi — GRX system management interface.
//
// Phase 0 deliverable and its exit gate: print the device inventory with every
// field sourced from the driver's capability queries. If a number appears here
// that grxGetDeviceProperties could not source, that is a bug in the runtime,
// not a formatting choice in this tool.
//
//   grx-smi            human-readable inventory
//   grx-smi --json     machine-readable, for CI comparison
//   grx-smi --caps     add the raw capability-ID dump

#include <grx/grx.h>

#include "../common/analog_gemm_text.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

const char* yes_no(int v) { return v ? "yes" : "no"; }

std::string bytes_human(size_t b) {
  static const char* unit[] = {"B", "KiB", "MiB", "GiB", "TiB"};
  double v = (double)b;
  int u = 0;
  while (v >= 1024.0 && u < 4) { v /= 1024.0; ++u; }
  char buf[64];
  std::snprintf(buf, sizeof(buf), (u == 0) ? "%.0f %s" : "%.1f %s", v, unit[u]);
  return buf;
}

std::string caps_list(unsigned c) {
  struct { unsigned bit; const char* name; } table[] = {
    {GRX_CAP_KERNEL_LAUNCH,      "launch"},
    {GRX_CAP_STREAMS,            "streams"},
    {GRX_CAP_EVENTS,             "events"},
    {GRX_CAP_MEMCPY,             "memcpy"},
    {GRX_CAP_GEMM,               "gemm"},
    {GRX_CAP_UNIFIED_ADDRESSING, "uva"},
    {GRX_CAP_TENSOR_CORE,        "tensor"},
    {GRX_CAP_ASYNC_COPY,         "async-copy"},
    {GRX_CAP_RAY_TRACING,        "raytrace"},
    {GRX_CAP_COOPERATIVE_LAUNCH, "cooperative"},
    {GRX_CAP_GLOBAL_ATOMICS,     "atomics"},
  };
  std::string s;
  for (auto& e : table) {
    if (c & e.bit) { if (!s.empty()) s += " "; s += e.name; }
  }
  return s.empty() ? "(none)" : s;
}

// Fields the stack cannot yet source report -1. Print that as "unknown" rather
// than as a number, so nobody reads a sentinel as data.
std::string int_or_unknown(int v) {
  return (v < 0) ? std::string("unknown") : std::to_string(v);
}

// The analog GEMM lines live in tools/common so a unit test can hold each form
// to its text; three of the four cannot be produced on a machine with no tile.
void print_analog(const grxAnalogGemm_t& a) {
  for (const std::string& line : grxtools::analog_gemm_lines(a))
    std::printf("%s\n", line.c_str());
}

void print_human(int index, const grxDeviceProp_t& p) {
  std::printf("Device %d: %s\n", index, p.name);
  std::printf("  compute capability     %d.%d\n",
              p.computeCapabilityMajor, p.computeCapabilityMinor);
  std::printf("  capabilities           %s\n", caps_list(p.capabilities).c_str());
  // A device with no memory of its own says whose it uses, before anything
  // below prints a row of zeros that would otherwise read as a fault.
  if (p.parentDevice >= 0)
    std::printf("  operands               device %d's memory; this device has none"
                " of its own\n", p.parentDevice);
  std::printf("\n  execution\n");
  std::printf("    SMs (cores x clusters) %d  (%d clusters, socket size %d)\n",
              p.multiProcessorCount, p.clusterCount, p.socketSize);
  std::printf("    warp size              %d threads\n", p.warpSize);
  if (p.capabilities & GRX_CAP_KERNEL_LAUNCH)
    std::printf("    warp shuffle           native\n");
  std::printf("    warps per SM           %d  (%d threads resident)\n",
              p.maxWarpsPerMultiProcessor,
              p.warpSize * p.maxWarpsPerMultiProcessor);
  std::printf("    issue width            %d\n", p.issueWidth);
  std::printf("    max threads per block  %d\n", p.maxThreadsPerBlock);
  std::printf("    barriers per core      %s\n",
              int_or_unknown(p.numBarriers).c_str());
  std::printf("\n  memory\n");
  std::printf("    global                 %s", bytes_human(p.totalGlobalMem).c_str());
  if (p.memBankCount > 0)
    std::printf("  (%d banks x %s)", p.memBankCount,
                bytes_human(p.memBankSize).c_str());
  std::printf("\n");
  std::printf("    shared per SM          %s\n",
              bytes_human(p.sharedMemPerMultiprocessor).c_str());
  std::printf("    cache line             %d B\n", p.cacheLineSize);
  std::printf("    peak bandwidth         %zu MB/s\n", p.peakMemoryBandwidthMBs);
  std::printf("    clock                  %d MHz\n", p.clockRateMHz);
  std::printf("    unified addressing     %s\n", yes_no(p.unifiedAddressing));
  std::printf("    managed memory         %s\n", yes_no(p.managedMemory));
  if (p.pinnedMemTotal > 0)
    std::printf("    pinned region          %s free of %s\n",
                bytes_human(p.pinnedMemFree).c_str(),
                bytes_human(p.pinnedMemTotal).c_str());

  // Surfaced prominently and unconditionally. A user comparing GRXCP numbers
  // against CUDA numbers needs to know which of them came from a software
  // stand-in before they draw a conclusion.
  std::printf("\n  software stand-ins in effect\n");
  std::printf("    event timing           %s\n",
              p.eventTimingIsDeviceSide
                  ? "device-side"
                  : "HOST CLOCK around execution (CP writes back no timestamps)");
  if (!p.eventTimingIsDeviceSide &&
      (p.backend == GRX_BACKEND_SIMX || p.backend == GRX_BACKEND_RTLSIM ||
       p.backend == GRX_BACKEND_GEM5 || p.backend == GRX_BACKEND_MODEL))
    std::printf("                           on a simulator that measures the "
                "SIMULATOR, not the device\n");
  std::printf("    __constant__           %s\n",
              p.constantMemoryIsGlobal ? "read-only global (no broadcast path)"
                                       : "constant cache");
  print_analog(p.analogGemm);
  // Not a stand-in -- the opposite. There is nothing standing in, and a kernel
  // that emits an AMO on a build without the A extension aborts the simulator
  // outright (cuda_mapping.md 7.16). Said here because the device toolchain
  // compiles -march=rv64imafd either way and will not warn.
  if (!(p.capabilities & GRX_CAP_GLOBAL_ATOMICS))
    std::printf("    atomics                ABSENT: no A extension in this "
                "build; an AMO aborts\n");
  std::printf("\n");
}

// AN UNRECOGNISED BACKEND IS "unknown", NOT "silicon".
//
// This was a chained ternary whose last arm was `: "silicon"`, so every value
// that is not one of the five named above -- including every value outside the
// enum -- printed as silicon. That is the single worst default available: the
// field exists so a caller can tell a simulator from a chip, and the fallthrough
// answered "chip" for anything it did not recognise.
//
// It is not hypothetical. The GRX930 team proposed three constants for this
// field (`NPU_DPI_BACKEND_EMULATION` 0x10, `SIMULATION` 0x11, `SILICON` 0x00)
// so that an attached software register model would stop being reported as
// silicon. Measured against the code as it stood, all three made it worse:
//
//   device->backend = ...                grx-smi --json said   backend_has_vm
//   NPU_DPI_BACKEND_EMULATION  (0x10)    "silicon"             no
//   NPU_DPI_BACKEND_SIMULATION (0x11)    "silicon"             no
//   NPU_DPI_BACKEND_SILICON    (0x00)    "simx"                YES
//
// The first two are the fabrication the constants were meant to prevent. The
// third collides with GRX_BACKEND_SIMX == 0 and would additionally turn on
// backend_has_vm, advertising managed memory on a device with no MMU
// (cuda_mapping.md 7.5 is the refusal that re-opens).
//
// `grxcp::backend_name` in context.cpp already gets this right -- it is a
// switch with a `return "unknown"` after it. This was a second, divergent copy
// of the same mapping, which is why one of them could be wrong for so long.
static const char* backend_json(grxBackend_t b) {
  switch (b) {
    case GRX_BACKEND_SIMX:    return "simx";
    case GRX_BACKEND_RTLSIM:  return "rtlsim";
    case GRX_BACKEND_XRT:     return "xrt";
    case GRX_BACKEND_OPAE:    return "opae";
    case GRX_BACKEND_GEM5:    return "gem5";
    case GRX_BACKEND_SILICON: return "silicon";
    case GRX_BACKEND_MODEL:   return "model";
  }
  return "unknown";
}

static const char* json_tri(int v) {
  return v < 0 ? "null" : (v ? "true" : "false");
}

static std::string json_num(int64_t v) {
  return v < 0 ? std::string("null") : std::to_string((long long)v);
}

void print_json(int index, const grxDeviceProp_t& p, bool last) {
  std::printf("  {\n");
  std::printf("    \"index\": %d,\n", index);
  std::printf("    \"name\": \"%s\",\n", p.name);
  std::printf("    \"backend\": \"%s\",\n", backend_json(p.backend));
  std::printf("    \"parentDevice\": %s,\n", json_num(p.parentDevice).c_str());
  std::printf("    \"computeCapability\": \"%d.%d\",\n",
              p.computeCapabilityMajor, p.computeCapabilityMinor);
  std::printf("    \"warpSize\": %d,\n", p.warpSize);
  std::printf("    \"warpsPerSM\": %d,\n", p.maxWarpsPerMultiProcessor);
  std::printf("    \"multiProcessorCount\": %d,\n", p.multiProcessorCount);
  std::printf("    \"clusterCount\": %d,\n", p.clusterCount);
  std::printf("    \"socketSize\": %d,\n", p.socketSize);
  std::printf("    \"issueWidth\": %d,\n", p.issueWidth);
  std::printf("    \"maxThreadsPerBlock\": %d,\n", p.maxThreadsPerBlock);
  std::printf("    \"totalGlobalMem\": %zu,\n", p.totalGlobalMem);
  std::printf("    \"sharedMemPerSM\": %zu,\n", p.sharedMemPerMultiprocessor);
  std::printf("    \"cacheLineSize\": %d,\n", p.cacheLineSize);
  std::printf("    \"clockRateMHz\": %d,\n", p.clockRateMHz);
  std::printf("    \"peakMemoryBandwidthMBs\": %zu,\n", p.peakMemoryBandwidthMBs);
  std::printf("    \"unifiedAddressing\": %s,\n", p.unifiedAddressing ? "true" : "false");
  std::printf("    \"managedMemory\": %s,\n", p.managedMemory ? "true" : "false");
  std::printf("    \"capabilities\": \"%s\",\n", caps_list(p.capabilities).c_str());
  std::printf("    \"warpShuffleIsEmulated\": %s,\n", p.warpShuffleIsEmulated ? "true" : "false");
  std::printf("    \"eventTimingIsDeviceSide\": %s,\n", p.eventTimingIsDeviceSide ? "true" : "false");
  std::printf("    \"constantMemoryIsGlobal\": %s,\n", p.constantMemoryIsGlobal ? "true" : "false");
  // null, not false and not 0, for what is unknown or does not apply: a
  // consumer that tests `emulated == false` must not take "cannot say" for it.
  const grxAnalogGemm_t& a = p.analogGemm;
  std::printf("    \"analogGemm\": {\n");
  std::printf("      \"emulated\": %s,\n", json_tri(a.gemmIsAnalogEmulated));
  std::printf("      \"tilePresent\": %s,\n", json_tri(a.tileIsPresent));
  std::printf("      \"activationBits\": %s,\n", json_num(a.activationBits).c_str());
  std::printf("      \"weightBits\": %s,\n", json_num(a.weightBits).c_str());
  std::printf("      \"adcBits\": %s,\n", json_num(a.adcBits).c_str());
  std::printf("      \"adcShift\": %s,\n", json_num(a.adcShift).c_str());
  std::printf("      \"seed\": %s,\n", json_num(a.seed).c_str());
  std::printf("      \"impairments\": %s,\n", json_num(a.impairments).c_str());
  std::printf("      \"impairmentsImplemented\": %s,\n",
              json_num(a.impairmentsImplemented).c_str());
  std::printf("      \"thermalSigmaQ8\": %s,\n", json_num(a.thermalSigmaQ8).c_str());
  std::printf("      \"shotCoefficientQ8\": %s,\n", json_num(a.shotCoefficientQ8).c_str());
  std::printf("      \"programmingSigmaQ8\": %s,\n", json_num(a.programmingSigmaQ8).c_str());
  std::printf("      \"driftSigmaQ8\": %s,\n", json_num(a.driftSigmaQ8).c_str());
  std::printf("      \"driftLog2Shots\": %s,\n", json_num(a.driftLog2Shots).c_str());
  std::printf("      \"driftClampQ8\": %s,\n", json_num(a.driftClampQ8).c_str());
  std::printf("      \"crosstalkQ8\": %s,\n", json_num(a.crosstalkQ8).c_str());
  std::printf("      \"loopModes\": %s,\n", json_num(a.loopModes).c_str());
  std::printf("      \"calibrationValid\": %s,\n", json_tri(a.calibrationValid));
  std::printf("      \"tileRows\": %s,\n", json_num(a.tileRows).c_str());
  std::printf("      \"tileCols\": %s,\n", json_num(a.tileCols).c_str());
  std::printf("      \"operandBits\": %s,\n", json_num(a.operandBits).c_str());
  std::printf("      \"accumulatorBits\": %s,\n", json_num(a.accumulatorBits).c_str());
  std::printf("      \"gemmIndex\": %s\n", json_num(a.gemmIndex).c_str());
  std::printf("    }\n");
  std::printf("  }%s\n", last ? "" : ",");
}

}  // namespace

int main(int argc, char** argv) {
  bool json = false;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--json")) json = true;
    else if (!std::strcmp(argv[i], "--help")) {
      std::printf("usage: grx-smi [--json]\n");
      return 0;
    } else {
      std::fprintf(stderr, "grx-smi: unknown option '%s'\n", argv[i]);
      return 2;
    }
  }

  // The RTL backend prints its configuration to stdout while it initialises
  // (Vortex.sv). Keep --json machine-readable by silencing stdout until the
  // device queries are done.
  int saved_stdout = -1;
  if (json) {
    std::fflush(stdout);
    saved_stdout = dup(fileno(stdout));
    if (saved_stdout >= 0) {
      std::FILE* devnull = std::fopen("/dev/null", "w");
      if (devnull) {
        dup2(fileno(devnull), fileno(stdout));
        std::fclose(devnull);
      }
    }
  }

  int count = 0;
  grxError_t err = grxGetDeviceCount(&count);
  if (err != grxSuccess) {
    std::fprintf(stderr, "grx-smi: %s (%s)\n", grxGetErrorString(err),
                 grxGetErrorName(err));
    return 1;
  }
  if (count == 0) {
    std::fprintf(stderr, "grx-smi: no GRX devices found\n");
    return 1;
  }

  std::vector<grxDeviceProp_t> props;
  props.reserve(count);
  for (int i = 0; i < count; ++i) {
    grxDeviceProp_t p{};
    err = grxGetDeviceProperties(&p, i);
    if (err != grxSuccess) {
      std::fprintf(stderr, "grx-smi: device %d: %s\n", i, grxGetErrorString(err));
      return 1;
    }
    props.push_back(p);
  }

  if (saved_stdout >= 0) {
    std::fflush(stdout);
    dup2(saved_stdout, fileno(stdout));
    close(saved_stdout);
  }

  if (json) std::printf("[\n");
  for (int i = 0; i < count; ++i) {
    if (json) print_json(i, props[i], i == count - 1);
    else      print_human(i, props[i]);
  }
  if (json) std::printf("]\n");
  return 0;
}
