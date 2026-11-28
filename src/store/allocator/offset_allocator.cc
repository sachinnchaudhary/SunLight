#include "store/allocator/offset_allocator.h"

#include <algorithm>
#include <bit>
#include <string>

namespace sunlight::store {

namespace {

constexpr uint32_t kMantissaBits = 3;
constexpr uint32_t kMantissa = 1u << kMantissaBits;  // 8 bins per power of two

uint64_t RoundUp(uint64_t v, uint64_t align) { return (v + align - 1) & ~(align - 1); }

} 
uint32_t SizeToBinFloor(uint64_t size) {
  if (size < kMantissa) return static_cast<uint32_t>(size);
  const uint32_t high_bit = 63 - static_cast<uint32_t>(std::countl_zero(size));
  const uint32_t shift = high_bit - kMantissaBits;
  const uint32_t mantissa = static_cast<uint32_t>(size >> shift) & (kMantissa - 1);
  return (shift + 1) * kMantissa + mantissa;
}

uint32_t SizeToBinCeil(uint64_t size) {
  if (size < kMantissa) return static_cast<uint32_t>(size);
  const uint32_t high_bit = 63 - static_cast<uint32_t>(std::countl_zero(size));
  const uint32_t shift = high_bit - kMantissaBits;
  const bool dropped_bits = (size & ((uint64_t{1} << shift) - 1)) != 0;
  return SizeToBinFloor(size) + (dropped_bits ? 1 : 0);  // carries into the exponent
}

uint64_t BinToSize(uint32_t bin) {
  const uint32_t exp = bin / kMantissa;
  const uint32_t mantissa = bin % kMantissa;
  if (exp == 0) return mantissa;
  return uint64_t{kMantissa | mantissa} << (exp - 1);
}

// ---- construction -------------------------------------------------------------

OffsetAllocator::OffsetAllocator(uint64_t capacity, uint64_t alignment) {
  alignment_ = std::bit_ceil(std::max<uint64_t>(alignment, 1));
  capacity_ = capacity & ~(alignment_ - 1);
  free_bytes_ = capacity_;
  std::fill(std::begin(bin_head_), std::end(bin_head_), kNoNode);
  if (capacity_ > 0) InsertFree(NewNode(0, capacity_));  // one region: everything
}

uint32_t OffsetAllocator::NewNode(uint64_t offset, uint64_t size) {
  uint32_t n;
  if (!spare_.empty()) {
    n = spare_.back();
    spare_.pop_back();
  } else {
    n = static_cast<uint32_t>(nodes_.size());
    nodes_.emplace_back();
  }
  const uint32_t gen = nodes_[n].gen + 1;  // new generation: old handles go stale
  nodes_[n] = Node{};
  nodes_[n].offset = offset;
  nodes_[n].size = size;
  nodes_[n].gen = gen;
  nodes_[n].alive = true;
  return n;
}

void OffsetAllocator::ReleaseNode(uint32_t n) {
  nodes_[n].alive = false;
  spare_.push_back(n);
}

void OffsetAllocator::InsertFree(uint32_t n) {
  const uint32_t bin = SizeToBinFloor(nodes_[n].size);
  nodes_[n].bin_prev = kNoNode;
  nodes_[n].bin_next = bin_head_[bin];
  if (bin_head_[bin] != kNoNode) nodes_[bin_head_[bin]].bin_prev = n;
  bin_head_[bin] = n;
  leaf_mask_[bin / kMantissa] |= static_cast<uint8_t>(1u << (bin % kMantissa));
  top_mask_ |= uint64_t{1} << (bin / kMantissa);
}

void OffsetAllocator::RemoveFree(uint32_t n) {
  const uint32_t bin = SizeToBinFloor(nodes_[n].size);
  const uint32_t prev = nodes_[n].bin_prev;
  const uint32_t next = nodes_[n].bin_next;
  if (prev != kNoNode) {
    nodes_[prev].bin_next = next;
  } else {
    bin_head_[bin] = next;
  }
  if (next != kNoNode) nodes_[next].bin_prev = prev;
  if (bin_head_[bin] == kNoNode) {  // bin now empty: clear its bits
    leaf_mask_[bin / kMantissa] &= static_cast<uint8_t>(~(1u << (bin % kMantissa)));
    if (leaf_mask_[bin / kMantissa] == 0) top_mask_ &= ~(uint64_t{1} << (bin / kMantissa));
  }
}

uint32_t OffsetAllocator::FindBin(uint32_t min_bin) const {
  if (min_bin >= kBins) return kNoNode;
  const uint32_t exp = min_bin / kMantissa;
  // Same exponent: any set mantissa bit at or above ours?
  const uint32_t leaf = leaf_mask_[exp] & (0xFFu << (min_bin % kMantissa)) & 0xFFu;
  if (leaf != 0) return exp * kMantissa + static_cast<uint32_t>(std::countr_zero(leaf));
  // Otherwise the smallest non-empty bin of any larger exponent.
  if (exp == 63) return kNoNode;
  const uint64_t top = top_mask_ & (~uint64_t{0} << (exp + 1));
  if (top == 0) return kNoNode;
  const uint32_t e = static_cast<uint32_t>(std::countr_zero(top));
  return e * kMantissa + static_cast<uint32_t>(std::countr_zero(uint32_t{leaf_mask_[e]}));
}

// ---- allocate / free ----------------------------------------------------------

Status OffsetAllocator::Allocate(uint64_t size, Allocation* out) {
  if (size == 0) return Status::InvalidArgument("allocation size must be > 0");
  if (size > capacity_) {
    return Status::ResourceExhausted("allocation of " + std::to_string(size) +
                                     " bytes exceeds segment capacity");
  }
  const uint64_t need = RoundUp(size, alignment_);

  std::lock_guard lock(mu_);
  // Fast path: the CEIL bin guarantees fit, so take the head of the first
  // non-empty bin at or above it. O(1).
  uint32_t n = kNoNode;
  const uint32_t bin = FindBin(SizeToBinCeil(need));
  if (bin != kNoNode) {
    n = bin_head_[bin];
  } else {
    // Slow path: regions in need's FLOOR bin may still be big enough (a bin
    // spans ~12% of sizes). Without this, e.g. allocating the entire free
    // space could fail. Only this one bin is scanned.
    for (uint32_t i = bin_head_[SizeToBinFloor(need)]; i != kNoNode; i = nodes_[i].bin_next) {
      if (nodes_[i].size >= need) {
        n = i;
        break;
      }
    }
  }
  if (n == kNoNode) {
    return Status::ResourceExhausted("no free region of " + std::to_string(need) + " bytes");
  }

  RemoveFree(n);
  const uint64_t rest = nodes_[n].size - need;
  if (rest > 0) {
    // Split: the tail becomes a new free region right after us.
    const uint32_t r = NewNode(nodes_[n].offset + need, rest);  // may grow nodes_
    nodes_[r].prev = n;
    nodes_[r].next = nodes_[n].next;
    if (nodes_[n].next != kNoNode) nodes_[nodes_[n].next].prev = r;
    nodes_[n].next = r;
    nodes_[n].size = need;
    InsertFree(r);
  }
  nodes_[n].used = true;
  // New generation on EVERY allocation: a record can be freed, merged and
  // handed out again at the same offset; an old handle must not free it.
  ++nodes_[n].gen;
  free_bytes_ -= need;
  ++num_allocations_;

  out->offset = nodes_[n].offset;
  out->size = need;
  out->node = n;
  out->gen = nodes_[n].gen;
  return Status::OK();
}

Status OffsetAllocator::Free(const Allocation& a) {
  std::lock_guard lock(mu_);
  if (!a.valid() || a.node >= nodes_.size() || !nodes_[a.node].alive ||
      !nodes_[a.node].used || nodes_[a.node].gen != a.gen || nodes_[a.node].offset != a.offset) {
    return Status::InvalidArgument("free of an invalid, stale or already-freed allocation");
  }
  uint32_t n = a.node;
  nodes_[n].used = false;
  free_bytes_ += nodes_[n].size;
  --num_allocations_;

  // Merge with a free left neighbour: it absorbs us.
  const uint32_t p = nodes_[n].prev;
  if (p != kNoNode && !nodes_[p].used) {
    RemoveFree(p);
    nodes_[p].size += nodes_[n].size;
    nodes_[p].next = nodes_[n].next;
    if (nodes_[n].next != kNoNode) nodes_[nodes_[n].next].prev = p;
    ReleaseNode(n);
    n = p;
  }
  // Merge with a free right neighbour: we absorb it.
  const uint32_t x = nodes_[n].next;
  if (x != kNoNode && !nodes_[x].used) {
    RemoveFree(x);
    nodes_[n].size += nodes_[x].size;
    nodes_[n].next = nodes_[x].next;
    if (nodes_[x].next != kNoNode) nodes_[nodes_[x].next].prev = n;
    ReleaseNode(x);
  }
  InsertFree(n);
  return Status::OK();
}

// ---- stats --------------------------------------------------------------------

uint64_t OffsetAllocator::free_bytes() const {
  std::lock_guard lock(mu_);
  return free_bytes_;
}

size_t OffsetAllocator::num_allocations() const {
  std::lock_guard lock(mu_);
  return num_allocations_;
}

uint64_t OffsetAllocator::LargestFreeRegion() const {
  std::lock_guard lock(mu_);
  if (top_mask_ == 0) return 0;
  const uint32_t exp = 63 - static_cast<uint32_t>(std::countl_zero(top_mask_));
  const uint32_t leaf = leaf_mask_[exp];
  const uint32_t bin = exp * kMantissa + (31 - static_cast<uint32_t>(std::countl_zero(leaf)));
  uint64_t best = 0;  // the highest bin holds the biggest region; scan just it
  for (uint32_t i = bin_head_[bin]; i != kNoNode; i = nodes_[i].bin_next) {
    best = std::max(best, nodes_[i].size);
  }
  return best;
}

}  
