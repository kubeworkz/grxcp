// GRXCP internal graph capture/replay.
//
// The recorder sits at the two places every block operation passes through:
// launch_common() for launches, and grxMemcpy()/grxMemcpyAsync() for copies.
// While a capture is active it appends an operation and suppresses it. Replay
// walks the list and calls the same paths again.
//
// Only device-to-device copies are recorded. A host copy's source or
// destination may be a stack temporary that is gone by replay time, and the
// block's own copies are device-to-device. Memsets are not recorded: the block
// has none, and the cycle probe's own clear() is a memset that must not end up
// in the graph.

#include "internal.h"
#include "grx_graph.h"

#include <string>
#include <utility>
#include <vector>

namespace grxcp {
namespace {

struct GraphOp {
  enum class Kind { Launch, Copy };

  Kind          kind = Kind::Launch;
  KernelBinding binding{};
  dim3_t        grid{1, 1, 1};
  dim3_t        block{1, 1, 1};
  dim3_t        cluster{1, 1, 1};
  size_t        shared = 0;
  std::vector<uint8_t> args;
  int           device = 0;
  grxStream_t   stream = nullptr;
  std::string   name;

  // Copy fields.
  void*       dst = nullptr;
  const void* src = nullptr;
  size_t      count = 0;
};

struct Capture {
  bool active = false;
  int  device = 0;
  std::vector<GraphOp> ops;
};

Capture g_capture;

}  // namespace

bool graph_record_launch(const KernelBinding& k, const dim3_t& grid,
                         const dim3_t& block, const dim3_t& cluster,
                         size_t shared, const void* args_blob, size_t args_size,
                         int device, grxStream_t stream) {
  if (!g_capture.active) return false;

  GraphOp op;
  op.kind = GraphOp::Kind::Launch;
  op.binding = k;
  op.grid = grid;
  op.block = block;
  op.cluster = cluster;
  op.shared = shared;
  if (args_blob && args_size)
    op.args.assign((const uint8_t*)args_blob,
                   (const uint8_t*)args_blob + args_size);
  op.device = device;
  op.stream = stream;
  op.name = (k.name && k.name[0]) ? k.name : "kernel";
  g_capture.ops.push_back(std::move(op));
  return true;
}

bool graph_record_copy(void* dst, const void* src, size_t count,
                       grxMemcpyKind kind) {
  if (!g_capture.active || count == 0) return false;

  bool d2d = (kind == grxMemcpyDeviceToDevice);
  if (kind == grxMemcpyDefault) {
    Mapping a{}, b{};
    d2d = lookup_device_pointer(dst, &a) && lookup_device_pointer(src, &b);
  }
  if (!d2d) return false;

  GraphOp op;
  op.kind = GraphOp::Kind::Copy;
  op.dst = dst;
  op.src = src;
  op.count = count;
  op.device = g_capture.device;
  op.name = "memcpy";
  g_capture.ops.push_back(std::move(op));
  return true;
}

}  // namespace grxcp

struct grxGraphImpl {
  std::vector<grxcp::GraphOp> ops;
  int device = 0;
};

extern "C" {

grxError_t grxGraphBeginCapture(grxStream_t stream) {
  (void)stream;
  if (grxcp::g_capture.active)
    return grxcp::set_error(grxErrorInvalidValue);
  grxcp::g_capture.active = true;
  grxcp::g_capture.device = grxcp::current_device_index();
  grxcp::g_capture.ops.clear();
  return grxSuccess;
}

grxError_t grxGraphEndCapture(grxGraph_t* graph) {
  if (!graph) return grxcp::set_error(grxErrorInvalidValue);
  if (!grxcp::g_capture.active)
    return grxcp::set_error(grxErrorInvalidValue);

  grxcp::g_capture.active = false;
  grxGraphImpl* g = new grxGraphImpl;
  g->ops = std::move(grxcp::g_capture.ops);
  g->device = grxcp::g_capture.device;
  grxcp::g_capture.ops.clear();
  *graph = g;
  return grxSuccess;
}

grxError_t grxGraphLaunch(grxGraph_t graph, grxStream_t stream) {
  if (!graph) return grxcp::set_error(grxErrorInvalidValue);
  if (grxcp::g_capture.active)
    return grxcp::set_error(grxErrorInvalidValue);
  // The recorded pointers belong to the device the graph was captured on, and
  // a copy resolves against the CURRENT device. Refuse a replay elsewhere
  // rather than resolve the same address in a different address space.
  if (grxcp::current_device_index() != graph->device)
    return grxcp::set_error(grxErrorInvalidValue);

  for (const grxcp::GraphOp& op : graph->ops) {
    if (op.kind == grxcp::GraphOp::Kind::Launch) {
      grxError_t e = grxcp::replay_launch(
          op.binding, op.grid, op.block, op.cluster, op.shared,
          op.args.empty() ? nullptr : op.args.data(), op.args.size(),
          op.device, stream);
      if (e != grxSuccess) return grxcp::set_error(e);
    } else {
      grxError_t e = grxMemcpyAsync(op.dst, op.src, op.count,
                                    grxMemcpyDeviceToDevice, stream);
      if (e != grxSuccess) return e;
    }
  }

  grxError_t e = grxcp::sync_stream(stream, graph->device);
  return (e == grxSuccess) ? e : grxcp::set_error(e);
}

grxError_t grxGraphDestroy(grxGraph_t graph) {
  delete graph;
  return grxSuccess;
}

size_t grxGraphOpCount(grxGraph_t graph) {
  return graph ? graph->ops.size() : 0;
}

grxError_t grxGraphGetOpDesc(grxGraph_t graph, size_t index,
                             grxGraphOpDesc* out) {
  if (!graph || !out || index >= graph->ops.size())
    return grxcp::set_error(grxErrorInvalidValue);

  const grxcp::GraphOp& op = graph->ops[index];
  *out = grxGraphOpDesc{};
  out->kind = (op.kind == grxcp::GraphOp::Kind::Launch)
                  ? GRX_GRAPH_OP_LAUNCH
                  : GRX_GRAPH_OP_COPY;
  out->name = op.name.c_str();
  out->grid[0] = op.grid.x;
  out->grid[1] = op.grid.y;
  out->grid[2] = op.grid.z;
  out->block[0] = op.block.x;
  out->block[1] = op.block.y;
  out->block[2] = op.block.z;
  out->shared = (unsigned)op.shared;
  out->args_size = (unsigned)op.args.size();
  out->device = op.device;
  return grxSuccess;
}

}  // extern "C"
