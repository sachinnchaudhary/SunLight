#pragma once

// The daemon's side of one GPU in the node: the KV pool, allocated here and
// mapped by the engine through CUDA IPC, and the copies between it, the
// host arenas and the other GPUs' pools (all in this process: full NVLink).
//  - write-through: device -> pinned host on the down stream, which first
//    waits for the engine's fence (its last KV write);
//  - restore: pinned host -> device on the up stream; each layer's landing
//    is recorded on an interprocess event and announced to the engine,
//    whose compute stream waits on it (no host sync on the hot path).
// Adjacent slots are copied as one run, as in CudaDeviceKv.

#include <cuda_runtime_api.h>

#include <atomic>
#include <memory>
#include <vector>

#include "trajectory/node/pooled_kv.h"
#include "trajectory/tier/host_tier.h"

namespace sunlight::trajectory {

class CudaIpcKv final : public node::PooledKv {
 public:
  // Pins every host arena for DMA (portable: any GPU of this process may
  // use it; an arena another GPU already pinned is left alone) and creates
  // `events` interprocess ready events.
  static Status Create(int device, const KvLayout& layout, const std::vector<HostTier*>& hosts,
                       uint32_t events, std::unique_ptr<CudaIpcKv>* out);
  ~CudaIpcKv() override;

  Status Attach(uint32_t slots, std::vector<uint8_t>* handle) override;
  void Detach() override;
  Status FenceFrom(const uint8_t* handle, size_t len) override;
  uint32_t events() const override { return static_cast<uint32_t>(ready_.size()); }
  Status EventHandle(uint32_t i, std::vector<uint8_t>* out) const override;

  Status CopyOut(const ChunkKey& c, uint8_t* dst) override;
  Status CopyIn(const ChunkKey& c, const uint8_t* src) override;
  // From another CudaIpcKv's pool (NVLink when the GPUs have it), on the up stream.
  Status CopyPeer(const ChunkKey& c, DeviceKv& src) override;
  Status FinishIn(TrajId block, uint32_t layer) override;
  void Pin(void* p, size_t len) override;
  void Unpin(void* p) override;

 private:
  CudaIpcKv(int device, const KvLayout& layout)
      : PooledKv(layout.num_layers, layout.PageBytes()), device_(device) {}
  Status Enqueue(const ChunkKey& c, uint8_t* host, bool to_host);

  int device_;
  cudaStream_t down_ = nullptr, up_ = nullptr;
  std::vector<cudaEvent_t> ready_;
  std::atomic<uint32_t> next_{0};
  std::vector<void*> pinned_;  // arenas this object registered
  void* pool_mem_ = nullptr;   // the pool (cudaMalloc here; engines map it)
  uint32_t pool_slots_ = 0;
};

// ---- engine process side ----------------------------------------------------------------

// The daemon's KV pool on this GPU, laid out [layer][slot][page], from the
// handle NodeClient::Attach returned. Mapped once; unmapped at exit.
Status OpenKvPool(const std::vector<uint8_t>& handle, void** pool);
// A write fence for NodeClient::Pause: an event the engine records right
// after the session's last KV write, created with
// cudaEventInterprocess | cudaEventDisableTiming.
Status ExportFence(cudaEvent_t ev, std::vector<uint8_t>* handle);
// A daemon "layer ready" event (from NodeClient::EventHandle), opened once.
Status OpenReadyEvent(const std::vector<uint8_t>& handle, cudaEvent_t* ev);

}  // namespace sunlight::trajectory
