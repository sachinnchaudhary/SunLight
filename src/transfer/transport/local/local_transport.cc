#include "transfer/transport/local/local_transport.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace sunlight::transfer {

LocalTransport::LocalTransport(LocalTransportConfig config) {
  const size_t n = std::max<size_t>(1, config.num_workers);
  workers_.reserve(n);
  for (size_t i = 0; i < n; ++i) {
  
    workers_.emplace_back(&LocalTransport::WorkerLoop, this);
  }
}

LocalTransport::~LocalTransport() {
  {
    std::lock_guard lock(mu_);
    stopping_ = true;
  }
  cv_.notify_all();                     
  for (std::thread& t : workers_) t.join();  

  for (Slice* s : queue_) s->MarkFailed();
  queue_.clear();
}

Status LocalTransport::SubmitSlices(const std::vector<Slice*>& slices) {
  {
    std::lock_guard lock(mu_);
    if (stopping_) return Status::TransportError("local transport is shutting down");
    queue_.insert(queue_.end(), slices.begin(), slices.end());
  }
 
  cv_.notify_all();  
  return Status::OK();
}

void LocalTransport::WorkerLoop() {
  while (true) {
    Slice* slice = nullptr;
    {
      std::unique_lock lock(mu_);
    
      cv_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
      if (stopping_) return;
      slice = queue_.front();
      queue_.pop_front();
    }
    Execute(slice);
  }
}

void LocalTransport::Execute(Slice* slice) {
  void* target = reinterpret_cast<void*>(static_cast<uintptr_t>(slice->target_addr));
  if (slice->opcode == OpCode::kWrite) {
    std::memmove(target, slice->source, slice->length);  // local -> target
  } else {
    std::memmove(slice->source, target, slice->length);  // target -> local
  }
  slice->MarkSuccess(); 
}

}  
