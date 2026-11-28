#include "transfer/transport/cuda/cuda_transport.h"

#include <algorithm>
#include <string>

namespace sunlight::transfer {

namespace {

void* ToPtr(uint64_t addr) { return reinterpret_cast<void*>(static_cast<uintptr_t>(addr)); }

int DeviceOf(const void* p) {
  cudaPointerAttributes attr{};
  if (cudaPointerGetAttributes(&attr, p) != cudaSuccess) {
    cudaGetLastError();  // clear the sticky "last error" so it doesn't leak
    return -1;
  }
  return (attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged)
             ? attr.device
             : -1;
}

class DeviceGuard {
 public:
  explicit DeviceGuard(int device) {
    cudaGetDevice(&prev_);
    if (device != prev_) cudaSetDevice(device);
    switched_ = device != prev_;
  }
  ~DeviceGuard() {
    if (switched_) cudaSetDevice(prev_);
  }
  DeviceGuard(const DeviceGuard&) = delete;
  DeviceGuard& operator=(const DeviceGuard&) = delete;

 private:
  int prev_ = 0;
  bool switched_ = false;
};

} 

CudaTransport::CudaTransport(CudaTransportConfig config) : config_(config) {}

Status CudaTransport::Start(const TransportContext& /*ctx*/) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
    cudaGetLastError();
    return Status::TransportError("no CUDA device");
  }
  int prev = 0;
  cudaGetDevice(&prev);
  const size_t per_dev = std::max<size_t>(1, config_.streams_per_device);
  streams_.resize(static_cast<size_t>(count));
  for (int d = 0; d < count; ++d) {
    cudaSetDevice(d);
    for (size_t i = 0; i < per_dev; ++i) {
      cudaStream_t s;
      if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
        cudaSetDevice(prev);
        return Status::TransportError("cudaStreamCreate failed");
      }
      streams_[static_cast<size_t>(d)].push_back(s);
    }
    for (int p = 0; p < count; ++p) {
      int can = 0;
      if (p != d && cudaDeviceCanAccessPeer(&can, d, p) == cudaSuccess && can) {
        cudaDeviceEnablePeerAccess(p, 0);
        cudaGetLastError(); 
      }
    }
  }
  cudaSetDevice(prev);

  started_ = true;
  poller_ = std::thread(&CudaTransport::PollLoop, this);
  return Status::OK();
}

CudaTransport::~CudaTransport() {
  if (!started_) return;
  {
    std::lock_guard lock(mu_);
    stopping_ = true;
  }
  cv_.notify_all();
  poller_.join();
  for (Pending& p : pending_) {
    const bool ok = cudaEventSynchronize(p.done) == cudaSuccess;
    cudaEventDestroy(p.done);
    ok ? p.slice->MarkSuccess() : p.slice->MarkFailed();
  }
  pending_.clear();
  for (auto& dev : streams_) {
    for (cudaStream_t s : dev) cudaStreamDestroy(s);
  }
}

Status CudaTransport::SubmitSlices(const std::vector<Slice*>& slices) {
  {
    std::lock_guard lock(mu_);
    // Nobody would ever poll these copies: the caller would wait forever.
    if (!started_ || stopping_) return Status::TransportError("cuda transport not running");
  }
  for (Slice* s : slices) Issue(s);
  cv_.notify_one();
  return Status::OK();
}

void CudaTransport::Issue(Slice* slice) {
  void* local = slice->source;
  void* remote = ToPtr(slice->target_addr);
  void* dst = slice->opcode == OpCode::kWrite ? remote : local;
  const void* src = slice->opcode == OpCode::kWrite ? local : remote;

  int dev = DeviceOf(dst);
  if (dev < 0) dev = DeviceOf(src);
  if (dev < 0) dev = 0; 
  if (static_cast<size_t>(dev) >= streams_.size()) {
    slice->MarkFailed();
    return;
  }
  const auto& dev_streams = streams_[static_cast<size_t>(dev)];
  cudaStream_t stream = dev_streams[next_stream_.fetch_add(1, std::memory_order_relaxed) %
                                    dev_streams.size()];

  DeviceGuard guard(dev);
  cudaEvent_t done;
  if (cudaEventCreateWithFlags(&done, cudaEventDisableTiming) != cudaSuccess) {
    cudaGetLastError();
    slice->MarkFailed();
    return;
  }
  if (cudaMemcpyAsync(dst, src, slice->length, cudaMemcpyDefault, stream) != cudaSuccess ||
      cudaEventRecord(done, stream) != cudaSuccess) {
    cudaGetLastError();
    cudaEventDestroy(done);
    slice->MarkFailed();
    return;
  }
  std::lock_guard lock(mu_);
  pending_.push_back({slice, done});
}

void CudaTransport::PollLoop() {
  std::vector<Pending> finished;
  std::vector<bool> finished_ok;
  while (true) {
    {
      std::unique_lock lock(mu_);
      cv_.wait(lock, [this] { return stopping_ || !pending_.empty(); });
      if (stopping_) return; 
      auto keep = std::remove_if(pending_.begin(), pending_.end(), [&](const Pending& p) {
        const cudaError_t e = cudaEventQuery(p.done);
        if (e == cudaErrorNotReady) return false;
        if (e != cudaSuccess) cudaGetLastError();
        finished.push_back(p);
        finished_ok.push_back(e == cudaSuccess);
        return true;
      });
      pending_.erase(keep, pending_.end());
    }
    for (size_t i = 0; i < finished.size(); ++i) {
      cudaEventDestroy(finished[i].done);
      finished_ok[i] ? finished[i].slice->MarkSuccess() : finished[i].slice->MarkFailed();
    }
    if (finished.empty()) std::this_thread::yield(); 
    finished.clear();
    finished_ok.clear();
  }
}

}  
