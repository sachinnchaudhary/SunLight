#pragma once

// DeviceKv over a real paged KV cache in GPU memory (T5). The inference
// engine owns the KV pool; it tells us where each page lives (PageFn) and
// what to do when a layer's pages may be reused (ReleaseFn).
//  - Device-contiguous pages are coalesced into one cudaMemcpyAsync.
//  - One stream per direction, both separate from the compute stream.
//  - The host arena is pinned once at creation; the movers' SSD staging
//    buffers through Pin().
//  - Restores are queued, not waited on: FinishIn records a per-layer
//    event, so the compute stream can cudaStreamWaitEvent on exactly the
//    layer it needs and start the moment it lands -- no CPU round trip.

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "common/status.h"
#include "trajectory/tier/host_tier.h"
#include "trajectory/tier/mover.h"

struct CUstream_st;
struct CUevent_st;

namespace sunlight::trajectory {

class CudaDeviceKv : public DeviceKv {
 public:
  // Device address of one page of a layer; nullptr if it isn't resident.
  using PageFn = std::function<uint8_t*(TrajId traj, uint32_t layer, uint32_t page)>;
  using ReleaseFn = std::function<void(TrajId traj, uint32_t layer)>;

  static Status Create(int device, uint64_t page_bytes, PageFn page, ReleaseFn release,
                       HostTier* host, std::unique_ptr<CudaDeviceKv>* out);
  ~CudaDeviceKv() override;

  Status CopyOut(const ChunkKey& c, uint8_t* dst) override;
  Status CopyIn(const ChunkKey& c, const uint8_t* src) override;
  Status FinishIn(TrajId traj, uint32_t layer) override;
  void Release(TrajId traj, uint32_t layer) override;
  void* ReadyEvent(TrajId traj, uint32_t layer) override;  // a cudaEvent_t
  Status FenceWrites(void* kv_written) override;             // a cudaEvent_t
  void Pin(void* p, size_t len) override;
  void Unpin(void* p) override;

 private:
  CudaDeviceKv(int device, uint64_t page_bytes, PageFn page, ReleaseFn release, HostTier* host);
  Status Enqueue(const ChunkKey& c, uint8_t* host, bool to_host);
  static ChunkKey LayerKey(TrajId traj, uint32_t layer) { return {traj, layer, 0, 0}; }

  int device_;
  uint64_t page_bytes_;
  PageFn page_;
  ReleaseFn release_;
  HostTier* host_;
  bool pinned_ = false;
  CUstream_st* down_ = nullptr;  // HBM -> host
  CUstream_st* up_ = nullptr;    // host -> HBM
  std::mutex mu_;                // events_: lane threads write, the engine reads
  // A layer's event exists from its restore being queued until Release:
  // never a stale one from an earlier restore.
  std::unordered_map<ChunkKey, CUevent_st*> events_;
};

}  // namespace sunlight::trajectory
