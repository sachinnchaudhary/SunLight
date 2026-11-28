#pragma once  

#include <cstdint>
#include <memory>
#include <mutex> 
#include <random>
#include <string>
#include <vector>

#include "common/status.h"
#include "store/allocator/offset_allocator.h"
#include "store/types.h"

namespace sunlight::store {  

    struct MountedSegment{  
        MountedSegment(std::string name, uint64_t base, uint64_t size, uint64_t alignment = 64) 
        : name(std::move(name)), base(base), allocator(size, alignment) { }

        double FreeRatio() const { 
            return allocator.capacity() == 0 
            ? 0.0  
            : static_cast<double>(allocator.free_bytes()) / 
            static_cast<double>(allocator.capacity());  
        }

        std::string name;  
        uint64_t base;  
        OffsetAllocator allocator;  
    };

    struct ReplicaAllocation { 
        MountedSegment* segment = nullptr; 
        Allocation alloc;  
        ReplicaDesc Desc() const {return {segment->name, segment->base + alloc.offset, alloc.size};  }
    };

    void FreeReplicas(std::vector<ReplicaAllocation>* replicas);  

    class AllocationStrategy {  
        public:  
        explicit AllocationStrategy(uint64_t seed);  
        virtual ~AllocationStrategy() = default;  

        virtual const char* name() const = 0; 
        Status Allocate(const std::vector<MountedSegment*>& segments, uint64_t size,  
        const ReplicateConfig& cfg, std::vector<ReplicaAllocation>* out);  
        protected:
  // Fill `out` up to `want` replicas, skipping segments already in `out`.
  virtual void Place(const std::vector<MountedSegment*>& segments, uint64_t size, size_t want,
                     std::vector<ReplicaAllocation>* out) = 0;

  // Shared helpers for subclasses.
  static bool Used(const std::vector<ReplicaAllocation>& out, const MountedSegment* s);
  static bool TryOne(MountedSegment* s, uint64_t size, std::vector<ReplicaAllocation>* out);
  void PlaceRandom(const std::vector<MountedSegment*>& segments, uint64_t size, size_t want,
                   std::vector<ReplicaAllocation>* out);
  size_t RandomIndex(size_t n);

 private:
  std::mutex rng_mu_;
  std::mt19937_64 rng_;
    };
class RandomStrategy final : public AllocationStrategy {
 public:
  explicit RandomStrategy(uint64_t seed = std::random_device{}()) : AllocationStrategy(seed) {}
  const char* name() const override { return "random"; }

 protected:
  void Place(const std::vector<MountedSegment*>& segments, uint64_t size, size_t want,
             std::vector<ReplicaAllocation>* out) override;
};

class FreeRatioFirstStrategy final : public AllocationStrategy {
 public:
  explicit FreeRatioFirstStrategy(uint64_t seed = std::random_device{}())
      : AllocationStrategy(seed) {}
  const char* name() const override { return "free_ratio_first"; }

 protected:
  void Place(const std::vector<MountedSegment*>& segments, uint64_t size, size_t want,
             std::vector<ReplicaAllocation>* out) override;
};
std::unique_ptr<AllocationStrategy> MakeAllocationStrategy(const std::string& name,
                                                           uint64_t seed = std::random_device{}());
}