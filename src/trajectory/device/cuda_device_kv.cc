#include "trajectory/device/cuda_device_kv.h"

#include <cuda_runtime_api.h>

#include <string>

namespace sunlight::trajectory {

namespace {
Status CudaError(const char* what, cudaError_t e) {
  return Status::TransportError(std::string(what) + ": " + cudaGetErrorString(e));
}
}

CudaDeviceKv::CudaDeviceKv(int device, uint64_t page_bytes, PageFn page, ReleaseFn release,
                           HostTier* host)
    : device_(device),
      page_bytes_(page_bytes),
      page_(std::move(page)),
      release_(std::move(release)),
      host_(host) {}

Status CudaDeviceKv::Create(int device, uint64_t page_bytes, PageFn page, ReleaseFn release,
                            HostTier* host, std::unique_ptr<CudaDeviceKv>* out) {
  std::unique_ptr<CudaDeviceKv> kv(
      new CudaDeviceKv(device, page_bytes, std::move(page), std::move(release), host));
  cudaError_t e = cudaSetDevice(device);
  if (e != cudaSuccess) return CudaError("cudaSetDevice", e);
  for (CUstream_st** s : {&kv->down_, &kv->up_}) {
    e = cudaStreamCreateWithFlags(s, cudaStreamNonBlocking);
    if (e != cudaSuccess) return CudaError("cudaStreamCreate", e);
  }
  if (host != nullptr && host->base() != nullptr) {
    e = cudaHostRegister(host->base(), host->capacity(), cudaHostRegisterDefault);
    if (e != cudaSuccess) return CudaError("cudaHostRegister", e);
    kv->pinned_ = true;
  }
  *out = std::move(kv);
  return Status::OK();
}

CudaDeviceKv::~CudaDeviceKv() {
  for (auto& [key, ev] : events_) cudaEventDestroy(ev);
  if (pinned_) cudaHostUnregister(host_->base());
  if (down_ != nullptr) cudaStreamDestroy(down_);
  if (up_ != nullptr) cudaStreamDestroy(up_);
}

Status CudaDeviceKv::CopyOut(const ChunkKey& c, uint8_t* dst) {
  Status s = Enqueue(c, dst, true);
  if (!s.ok()) return s;
  const cudaError_t e = cudaStreamSynchronize(down_);  // write-through: done on return
  return e == cudaSuccess ? Status::OK() : CudaError("cudaStreamSynchronize", e);
}

Status CudaDeviceKv::CopyIn(const ChunkKey& c, const uint8_t* src) {
  return Enqueue(c, const_cast<uint8_t*>(src), false);  // only read in this direction
}

Status CudaDeviceKv::FinishIn(TrajId traj, uint32_t layer) {
  cudaError_t e = cudaSetDevice(device_);
  if (e != cudaSuccess) return CudaError("cudaSetDevice", e);
  cudaEvent_t ev = nullptr;
  e = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
  if (e != cudaSuccess) return CudaError("cudaEventCreate", e);
  e = cudaEventRecord(ev, up_);  // after every queued piece of this layer
  if (e != cudaSuccess) {
    cudaEventDestroy(ev);
    return CudaError("cudaEventRecord", e);
  }
  {
    std::lock_guard<std::mutex> lock(mu_);
    CUevent_st*& slot = events_[LayerKey(traj, layer)];
    if (slot != nullptr) cudaEventDestroy(slot);
    slot = ev;  // published: compute may wait on it from now on
  }
  // The lane waits so the host source (arena extent or staging) can be reused.
  e = cudaEventSynchronize(ev);
  return e == cudaSuccess ? Status::OK() : CudaError("cudaEventSynchronize", e);
}

void CudaDeviceKv::Release(TrajId traj, uint32_t layer) {
  {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = events_.find(LayerKey(traj, layer));
    if (it != events_.end()) {
      cudaEventDestroy(it->second);  // safe even if a stream still waits on it
      events_.erase(it);
    }
  }
  release_(traj, layer);
}

void* CudaDeviceKv::ReadyEvent(TrajId traj, uint32_t layer) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = events_.find(LayerKey(traj, layer));
  return it == events_.end() ? nullptr : it->second;
}

Status CudaDeviceKv::FenceWrites(void* kv_written) {
  cudaError_t e = cudaSetDevice(device_);
  if (e != cudaSuccess) return CudaError("cudaSetDevice", e);
  // Everything queued on the write-through stream after this runs only once
  // the compute stream has passed the event.
  e = cudaStreamWaitEvent(down_, static_cast<cudaEvent_t>(kv_written), 0);
  return e == cudaSuccess ? Status::OK() : CudaError("cudaStreamWaitEvent", e);
}

void CudaDeviceKv::Pin(void* p, size_t len) {
  cudaSetDevice(device_);
  (void)cudaHostRegister(p, len, cudaHostRegisterDefault);  // best effort: still works unpinned
}

void CudaDeviceKv::Unpin(void* p) {
  cudaSetDevice(device_);
  (void)cudaHostUnregister(p);
}

Status CudaDeviceKv::Enqueue(const ChunkKey& c, uint8_t* host, bool to_host) {
  cudaError_t e = cudaSetDevice(device_);  // per calling thread
  if (e != cudaSuccess) return CudaError("cudaSetDevice", e);
  cudaStream_t stream = to_host ? down_ : up_;
  for (uint32_t i = 0; i < c.num_pages;) {
    uint8_t* run = page_(c.traj, c.layer, c.first_page + i);
    if (run == nullptr) return Status::NotFound("page not resident in HBM");
    uint32_t n = 1;  // extend while the next page sits right after this run
    while (i + n < c.num_pages &&
           page_(c.traj, c.layer, c.first_page + i + n) == run + uint64_t{n} * page_bytes_) {
      ++n;
    }
    uint8_t* h = host + uint64_t{i} * page_bytes_;
    const size_t len = uint64_t{n} * page_bytes_;
    e = to_host ? cudaMemcpyAsync(h, run, len, cudaMemcpyDeviceToHost, stream)
                : cudaMemcpyAsync(run, h, len, cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) return CudaError("cudaMemcpyAsync", e);
    i += n;
  }
  return Status::OK();
}

}  // namespace sunlight::trajectory
