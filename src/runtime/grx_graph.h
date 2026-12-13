// GRXCP internal graph capture/replay. Not installed; not part of the public
// ABI.
//
// This is the first step of the graph milestone: record the launches and
// device-to-device copies a block issues, then replay them. Capture executes
// nothing; the recorded operations run on replay. It does NOT fuse anything.
//
// The graph borrows kernel handles and device pointers. Replay it before the
// modules unload and before the recorded buffers are freed.

#ifndef GRXCP_GRAPH_H
#define GRXCP_GRAPH_H

#include <grx/grx.h>

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct grxGraphImpl* grxGraph_t;

enum {
  GRX_GRAPH_OP_LAUNCH = 0,
  GRX_GRAPH_OP_COPY   = 1
};

typedef struct grxGraphOpDesc {
  int         kind;       // GRX_GRAPH_OP_LAUNCH or GRX_GRAPH_OP_COPY
  const char* name;       // kernel name, or "memcpy"
  unsigned    grid[3];
  unsigned    block[3];
  unsigned    shared;
  unsigned    args_size;
  int         device;
} grxGraphOpDesc;

// Start capturing. Recorded launches and device-to-device copies do not
// execute. One capture at a time per process.
grxError_t grxGraphBeginCapture(grxStream_t stream);
// Stop recording and return the graph. The caller owns it.
grxError_t grxGraphEndCapture(grxGraph_t* graph);
// Replay every recorded operation on `stream`, then wait for it to finish.
grxError_t grxGraphLaunch(grxGraph_t graph, grxStream_t stream);
grxError_t grxGraphDestroy(grxGraph_t graph);

size_t grxGraphOpCount(grxGraph_t graph);
grxError_t grxGraphGetOpDesc(grxGraph_t graph, size_t index,
                             grxGraphOpDesc* out);

#ifdef __cplusplus
}
#endif

#endif  // GRXCP_GRAPH_H
