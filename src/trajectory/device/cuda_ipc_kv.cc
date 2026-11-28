#include "trajectory/device/cuda_ipc_kv.h"

#include <cstring>
#include <string>

namespace sunlight::trajectory {

namespace {
Status CudaError(const char* what, cudaError_t e) {
  return Status::TransportError(std::string(what) + ": " + cudaGetErrorString(e));
}
}  // namespace

Status CudaIpcKv::Create(int device, const KvLayout& layout, const std::vector<HostTier*>& hosts,
                         uint32_t events, std::unique_ptr<CudaIpcKv>* out) {
  std::unique_ptr<CudaIpcKv> kv(new CudaIpcKv(device, layout));
  cudaError_t e = cudaSetDevice(device);
  if (e != cudaSuccess) return CudaError("cudaSetDevice", e);
  for (cudaStream_t* s : {&kv->down_, &kv->up_}) {
    e = cudaStreamCreateWithFlags(s, cudaStreamNonBlocking);
    if (e != cudaSuccess) return CudaError("cudaStreamCreate", e);
  }
  for (HostTier* h : hosts) {
    e = cudaHostRegister(h->base(), h->capacity(), cudaHostRegisterPortable);
    if (e == cudaSuccess) {
      kv->pinned_.push_back(h->base());
    } else if (e == cudaErrorHostMemoryAlreadyRegistered) {
      cudaGetLastError();  // another GPU of this process pinned it already
    } else {
      return CudaError("cudaHostRegister", e);
    }
  }
  // GPU -> GPU copies take NVLink / PCIe P2P only with peer access on;
  // without it cudaMemcpyPeer silently stages through host memory.
  int count = 0;
  cudaGetDeviceCount(&count);
  for (int p = 0; p < count; ++p) {
    int can = 0;
    if (p == device || cudaDeviceCanAccessPeer(&can, device, p) != cudaSuccess || !can) continue;
    e = cudaDeviceEnablePeerAccess(p, 0);
    if (e == cudaErrorPeerAccessAlreadyEnabled) {
      cudaGetLastError();
    } else if (e != cudaSuccess) {
      return CudaError("cudaDeviceEnablePeerAccess", e);
    }
  }
  for (uint32_t i = 0; i < events; ++i) {
    cudaEvent_t ev = nullptr;
    e = cudaEventCreateWithFlags(&ev, cudaEventInterprocess | cudaEventDisableTiming);
    if (e != cudaSuccess) return CudaError("cudaEventCreate", e);
    kv->ready_.push_back(ev);
  }
  *out = std::move(kv);
  return Status::OK();
}

CudaIpcKv::~CudaIpcKv() {
  cudaSetDevice(device_);
  if (down_ != nullptr) cudaStreamSynchronize(down_);
  if (up_ != nullptr) cudaStreamSynchronize(up_);
  for (cudaEvent_t ev : ready_) cudaEventDestroy(ev);
  if (pool_mem_ != nullptr) cudaFree(pool_mem_);
  for (void* p : pinned_) cudaHostUnregister(p);
  if (down_ != nullptr) cudaStreamDestroy(down_);
  if (up_ != nullptr) cudaStreamDestroy(up_);
}

Status CudaIpcKv::Attach(uint32_t slots, std::vector<uint8_t>* handle) {
  if (attached()) return Status::AlreadyExists("an engine is attached to this GPU already");
  cudaError_t e = cudaSetDevice(device_);
  if (e != cudaSuccess) return CudaError("cudaSetDevice", e);
  if (pool_mem_ != nullptr && pool_slots_ != slots) {  // a rejoin with another size
    cudaFree(pool_mem_);
    pool_mem_ = nullptr;
  }
  if (pool_mem_ == nullptr) {
    e = cudaMalloc(&pool_mem_, uint64_t{layers()} * slots * page_bytes());
    if (e != cudaSuccess) {
      pool_mem_ = nullptr;
      return CudaError("cudaMalloc (KV pool)", e);
    }
    pool_slots_ = slots;
  }
  cudaIpcMemHandle_t h;
  e = cudaIpcGetMemHandle(&h, pool_mem_);
  if (e != cudaSuccess) return CudaError("cudaIpcGetMemHandle", e);
  const auto* b = reinterpret_cast<const uint8_t*>(&h);
  handle->assign(b, b + sizeof(h));
  SetPool(static_cast<uint8_t*>(pool_mem_), slots);
  return Status::OK();
}

void CudaIpcKv::Detach() {
  cudaSetDevice(device_);
  cudaStreamSynchronize(down_);
  cudaStreamSynchronize(up_);
  cudaGetLastError();
  PooledKv::Detach();  // the pool stays: the next engine on this GPU maps it again
}

Status CudaIpcKv::FenceFrom(const uint8_t* handle, size_t len) {
  if (len != sizeof(cudaIpcEventHandle_t)) return Status::InvalidArgument("not a CUDA IPC event handle");
  cudaIpcEventHandle_t h;
  std::memcpy(&h, handle, sizeof(h));
  cudaError_t e = cudaSetDevice(device_);
  if (e != cudaSuccess) return CudaError("cudaSetDevice", e);
  cudaEvent_t ev = nullptr;
  e = cudaIpcOpenEventHandle(&ev, h);
  if (e != cudaSuccess) return CudaError("cudaIpcOpenEventHandle", e);
  // Every copy queued on the down stream from now on waits for the engine's
  // last KV write. The wait is captured here, so the event may go at once.
  e = cudaStreamWaitEvent(down_, ev, 0);
  cudaEventDestroy(ev);
  return e == cudaSuccess ? Status::OK() : CudaError("cudaStreamWaitEvent", e);
}

Status CudaIpcKv::EventHandle(uint32_t i, std::vector<uint8_t>* out) const {
  if (i >= ready_.size()) return Status::NotFound("no such ready event");
  cudaIpcEventHandle_t h;
  const cudaError_t e = cudaIpcGetEventHandle(&h, ready_[i]);
  if (e != cudaSuccess) return CudaError("cudaIpcGetEventHandle", e);
  const auto* b = reinterpret_cast<const uint8_t*>(&h);
  out->assign(b, b + sizeof(h));
  return Status::OK();
}

Status CudaIpcKv::Enqueue(const ChunkKey& c, uint8_t* host, bool to_host) {
  cudaError_t e = cudaSetDevice(device_);  // per calling thread
  if (e != cudaSuccess) return CudaError("cudaSetDevice", e);
  cudaStream_t stream = to_host ? down_ : up_;
  const uint64_t pb = page_bytes();
  for (uint32_t i = 0; i < c.num_pages;) {
    uint8_t* run = Page(c.traj, c.layer, c.first_page + i);
    if (run == nullptr) return Status::ResourceExhausted("no page slot on this GPU");
    uint32_t n = 1;  // extend while the next page's slot sits right after this run
    while (i + n < c.num_pages && Page(c.traj, c.layer, c.first_page + i + n) == run + uint64_t{n} * pb) {
      ++n;
    }
    uint8_t* h = host + uint64_t{i} * pb;
    const size_t len = uint64_t{n} * pb;
    e = to_host ? cudaMemcpyAsync(h, run, len, cudaMemcpyDeviceToHost, stream)
                : cudaMemcpyAsync(run, h, len, cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) return CudaError("cudaMemcpyAsync", e);
    i += n;
  }
  return Status::OK();
}

Status CudaIpcKv::CopyOut(const ChunkKey& c, uint8_t* dst) {
  Status s = Enqueue(c, dst, true);
  if (!s.ok()) return s;
  const cudaError_t e = cudaStreamSynchronize(down_);  // write-through: done on return
  return e == cudaSuccess ? Status::OK() : CudaError("cudaStreamSynchronize", e);
}

Status CudaIpcKv::CopyIn(const ChunkKey& c, const uint8_t* src) {
  return Enqueue(c, const_cast<uint8_t*>(src), false);  // only read in this direction
}

Status CudaIpcKv::CopyPeer(const ChunkKey& c, DeviceKv& src_dev) {
  auto* src = dynamic_cast<CudaIpcKv*>(&src_dev);
  if (src == nullptr) return Status::InvalidArgument("peer is not a CUDA IPC device");
  cudaError_t e = cudaSetDevice(device_);
  if (e != cudaSuccess) return CudaError("cudaSetDevice", e);
  const uint64_t pb = page_bytes();
  for (uint32_t i = 0; i < c.num_pages;) {
    uint8_t* to = Page(c.traj, c.layer, c.first_page + i);
    uint8_t* from = src->Page(c.traj, c.layer, c.first_page + i);
    if (to == nullptr || from == nullptr) return Status::ResourceExhausted("no page slot");
    uint32_t n = 1;  // extend while both sides stay contiguous
    while (i + n < c.num_pages && Page(c.traj, c.layer, c.first_page + i + n) == to + uint64_t{n} * pb &&
           src->Page(c.traj, c.layer, c.first_page + i + n) == from + uint64_t{n} * pb) {
      ++n;
    }
    // Both pools belong to this process (UVA, peer access on): NVLink speed.
    e = cudaMemcpyAsync(to, from, uint64_t{n} * pb, cudaMemcpyDefault, up_);
    if (e != cudaSuccess) return CudaError("cudaMemcpyAsync (peer)", e);
    i += n;
  }
  return Status::OK();
}

Status CudaIpcKv::FinishIn(TrajId block, uint32_t layer) {
  cudaError_t e = cudaSetDevice(device_);
  if (e != cudaSuccess) return CudaError("cudaSetDevice", e);
  if (ready_.empty()) {
    e = cudaStreamSynchronize(up_);
    return e == cudaSuccess ? Status::OK() : CudaError("cudaStreamSynchronize", e);
  }
  // Reusing an event is safe: an engine that waits late waits on a later
  // point of the same stream, never an earlier one.
  const uint32_t k = next_.fetch_add(1, std::memory_order_relaxed) % static_cast<uint32_t>(ready_.size());
  e = cudaEventRecord(ready_[k], up_);  // after every queued piece of this layer
  if (e != cudaSuccess) return CudaError("cudaEventRecord", e);
  Ready(block, layer, k);  // the engine's compute may wait on it from now on
  // The lane waits so the host source (arena extent or staging) can be reused.
  e = cudaEventSynchronize(ready_[k]);
  return e == cudaSuccess ? Status::OK() : CudaError("cudaEventSynchronize", e);
}

void CudaIpcKv::Pin(void* p, size_t len) {
  cudaSetDevice(device_);
  (void)cudaHostRegister(p, len, cudaHostRegisterPortable);  // best effort: still works unpinned
}

void CudaIpcKv::Unpin(void* p) {
  cudaSetDevice(device_);
  (void)cudaHostUnregister(p);
}

// ---- engine process side ----------------------------------------------------------------

Status OpenKvPool(const std::vector<uint8_t>& handle, void** pool) {
  if (handle.size() != sizeof(cudaIpcMemHandle_t)) return Status::InvalidArgument("not a CUDA IPC memory handle");
  cudaIpcMemHandle_t h;
  std::memcpy(&h, handle.data(), sizeof(h));
  const cudaError_t e = cudaIpcOpenMemHandle(pool, h, cudaIpcMemLazyEnablePeerAccess);
  return e == cudaSuccess ? Status::OK() : CudaError("cudaIpcOpenMemHandle", e);
}

Status ExportFence(cudaEvent_t ev, std::vector<uint8_t>* handle) {
  cudaIpcEventHandle_t h;
  const cudaError_t e = cudaIpcGetEventHandle(&h, ev);
  if (e != cudaSuccess) return CudaError("cudaIpcGetEventHandle", e);
  const auto* b = reinterpret_cast<const uint8_t*>(&h);
  handle->assign(b, b + sizeof(h));
  return Status::OK();
}

Status OpenReadyEvent(const std::vector<uint8_t>& handle, cudaEvent_t* ev) {
  if (handle.size() != sizeof(cudaIpcEventHandle_t)) return Status::InvalidArgument("not a CUDA IPC event handle");
  cudaIpcEventHandle_t h;
  std::memcpy(&h, handle.data(), sizeof(h));
  const cudaError_t e = cudaIpcOpenEventHandle(ev, h);
  return e == cudaSuccess ? Status::OK() : CudaError("cudaIpcOpenEventHandle", e);
}

}  // namespace sunlight::trajectory
