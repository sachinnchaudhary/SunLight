#pragma once

#include <cuda_runtime_api.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <thread>
#include <vector>

#include "transfer/transport/transport.h"

namespace sunlight::transfer {

struct CudaTransportConfig {
  size_t streams_per_device = 2;  
};

class CudaTransport final : public Transport {
 public:
  explicit CudaTransport(CudaTransportConfig config = {});
  ~CudaTransport() override;

  CudaTransport(const CudaTransport&) = delete;
  CudaTransport& operator=(const CudaTransport&) = delete;

  const char* name() const override { return "cuda"; }
  Status Start(const TransportContext& ctx) override;
  bool CanReach(const SegmentDesc& target) const override {
    return IsSegmentInProcess(target.name);
  }
  size_t preferred_slice_size() const override { return 4u << 20; }
  Status SubmitSlices(const std::vector<Slice*>& slices) override;

  int device_count() const { return static_cast<int>(streams_.size()); }

 private:
  struct Pending {
    Slice* slice;
    cudaEvent_t done;  
  };

  void Issue(Slice* slice);
  void PollLoop();

  CudaTransportConfig config_;
  std::vector<std::vector<cudaStream_t>> streams_; 
  std::atomic<size_t> next_stream_{0};            

  std::mutex mu_;  // guards pending_ and stopping_
  std::condition_variable cv_;
  std::vector<Pending> pending_;
  bool stopping_ = false;
  bool started_ = false;
  std::thread poller_;
};

}  
