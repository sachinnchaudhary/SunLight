#include "store/allocator/allocation_strategy.h"

#include <algorithm>

namespace sunlight::store {

namespace {
constexpr size_t kMaxProbes = 100;   // cap on segments tried by the random walk
constexpr size_t kSamplePerReplica = 6;
}  // namespace

void FreeReplicas(std::vector<ReplicaAllocation>* replicas) {
  for (auto& r : *replicas) r.segment->allocator.Free(r.alloc);
  replicas->clear();
}

// ---- base --------------------------------------------------------------------

AllocationStrategy::AllocationStrategy(uint64_t seed) : rng_(seed) {}

size_t AllocationStrategy::RandomIndex(size_t n) {
  std::lock_guard lock(rng_mu_);
  return static_cast<size_t>(rng_() % n);
}

bool AllocationStrategy::Used(const std::vector<ReplicaAllocation>& out,
                              const MountedSegment* s) {
  return std::any_of(out.begin(), out.end(),
                     [s](const ReplicaAllocation& r) { return r.segment == s; });
}

bool AllocationStrategy::TryOne(MountedSegment* s, uint64_t size,
                                std::vector<ReplicaAllocation>* out) {
  if (Used(*out, s)) return false;  // never two replicas on one segment
  ReplicaAllocation r;
  r.segment = s;
  if (!s->allocator.Allocate(size, &r.alloc).ok()) return false;
  out->push_back(r);
  return true;
}

Status AllocationStrategy::Allocate(const std::vector<MountedSegment*>& segments, uint64_t size,
                                    const ReplicateConfig& cfg,
                                    std::vector<ReplicaAllocation>* out) {
  out->clear();
  if (size == 0) return Status::InvalidArgument("object size must be > 0");
  if (cfg.replica_num == 0) return Status::InvalidArgument("replica_num must be > 0");
  if (segments.empty()) return Status::ResourceExhausted("no segment is mounted");
  // 1. Preferred segment first (data locality: e.g. the writer's own RAM).
  if (!cfg.preferred_segment.empty()) {
    for (MountedSegment* s : segments) {
      if (s->name == cfg.preferred_segment) {
        TryOne(s, size, out);
        break;
      }
    }
  }
  // 2. The strategy places the rest.
  const size_t want = std::min(cfg.replica_num, segments.size());
  if (out->size() < want) Place(segments, size, want, out);

  if (out->empty()) {
    return Status::ResourceExhausted("no segment has " + std::to_string(size) + " free bytes");
  }
  return Status::OK();  // possibly fewer than replica_num: best effort
}

void AllocationStrategy::PlaceRandom(const std::vector<MountedSegment*>& segments, uint64_t size,
                                     size_t want, std::vector<ReplicaAllocation>* out) {
  // Random start, then consecutive segments: O(1) choice, no shared state
  // besides the RNG, and the cap keeps a nearly-full cluster from scanning
  // every segment on every Put.
  const size_t n = segments.size();
  const size_t start = RandomIndex(n);
  const size_t probes = std::min(kMaxProbes, n);
  for (size_t i = 0; i < probes && out->size() < want; ++i) {
    TryOne(segments[(start + i) % n], size, out);
  }
}



void RandomStrategy::Place(const std::vector<MountedSegment*>& segments, uint64_t size,
                           size_t want, std::vector<ReplicaAllocation>* out) {
  PlaceRandom(segments, size, want, out);
}



void FreeRatioFirstStrategy::Place(const std::vector<MountedSegment*>& segments, uint64_t size,
                                   size_t want, std::vector<ReplicaAllocation>* out) {
  // Sample K consecutive segments from a random start...
  const size_t n = segments.size();
  const size_t k = std::min(kSamplePerReplica * (want - out->size()), n);
  const size_t start = RandomIndex(n);
  std::vector<std::pair<double, MountedSegment*>> cands;
  cands.reserve(k);
  for (size_t i = 0; i < k; ++i) {
    MountedSegment* s = segments[(start + i) % n];
    cands.emplace_back(s->FreeRatio(), s);
  }
  // ...and try them emptiest first.
  std::sort(cands.begin(), cands.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
  for (const auto& [ratio, s] : cands) {
    if (out->size() >= want) return;
    TryOne(s, size, out);
  }
  // Sampled ones were full or too fragmented: random walk for the rest.
  if (out->size() < want) PlaceRandom(segments, size, want, out);
}

std::unique_ptr<AllocationStrategy> MakeAllocationStrategy(const std::string& name, uint64_t seed) {
  if (name == "random") return std::make_unique<RandomStrategy>(seed);
  if (name == "free_ratio_first") return std::make_unique<FreeRatioFirstStrategy>(seed);
  return nullptr;
}

}  
