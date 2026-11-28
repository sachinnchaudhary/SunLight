#pragma once
#include <vector>

#include "common/status.h"
#include "metadata/metadata_store.h"
#include "transfer/batch.h"
#include "transfer/segment.h"

namespace sunlight::transfer {

struct TransportContext {
  const LocalSegment* local = nullptr;     
  metadata::MetadataStore* store = nullptr;  
};

class Transport {
 public:
  virtual ~Transport() = default;
  virtual const char* name() const = 0;
  virtual Status Start(const TransportContext& /*ctx*/) { return Status::OK(); }

  virtual bool CanReach(const SegmentDesc& /*target*/) const { return true; }

  // Slice size this transport wants; 0 = use the engine default.
  // TCP returns "no slicing": every slice is a request/reply round trip, so
  // fewer, bigger slices win (Mooncake TCP also sends one slice per request).
  // RDMA will want ~64K so slices can spread across NICs.
  virtual size_t preferred_slice_size() const { return 0; }

  virtual Status SubmitSlices(const std::vector<Slice*>& slices) = 0;

  // The engine calls these for every local buffer: after Start for buffers
  // that already exist, then on each (un)register. Transports that need
  // per-buffer setup (RDMA: ibv_reg_mr + publish the rkey) override them.
  virtual Status OnRegisterMemory(const BufferDesc& /*buf*/) { return Status::OK(); }
  virtual void OnUnregisterMemory(uint64_t /*addr*/) {}
};

}
