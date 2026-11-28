#include "trajectory/tier/host_tier.h"

#include <algorithm>
#include <cstring>

namespace sunlight::trajectory {

HostTier::HostTier(uint64_t capacity, uint64_t page_bytes, int numa)
    : page_bytes_(page_bytes), alloc_(capacity) {
  if (NumaArena::Create(numa, capacity, &arena_).ok()) base_ = arena_->base();
}

HostTier::~HostTier() = default;  // the arena unmaps itself

Status HostTier::Reserve(const ChunkKey& c, uint8_t** dst) {
  std::lock_guard<std::mutex> lock(mu_);
  auto [it, fresh] = layers_.try_emplace({c.traj, c.layer});
  std::vector<Extent>& ext = it->second;
  // Extents [keep, end) are replaced. One that straddles first_page (its
  // tail page went stale) is merged into the new extent, so the arena holds
  // exactly the layer's pages: the Policy's accounting stays true.
  size_t keep = ext.size();
  while (keep > 0 && ext[keep - 1].first >= c.first_page) --keep;
  const bool merge = keep > 0 && ext[keep - 1].first + ext[keep - 1].pages > c.first_page;
  if (merge) --keep;
  const uint32_t start = merge ? ext[keep].first : c.first_page;
  const uint32_t total = c.first_page + c.num_pages - start;
  store::Allocation a;
  Status s = alloc_.Allocate(uint64_t{total} * page_bytes_, &a);
  if (!s.ok()) {  // nothing changed
    if (fresh) layers_.erase(it);
    return s;
  }
  const uint64_t head = uint64_t{c.first_page - start} * page_bytes_;
  if (merge) std::memcpy(base_ + a.offset, base_ + ext[keep].a.offset, head);
  for (size_t i = keep; i < ext.size(); ++i) (void)alloc_.Free(ext[i].a);
  ext.resize(keep);
  ext.push_back({start, total, a});
  *dst = base_ + a.offset + head;
  return Status::OK();
}

Status HostTier::Visit(TrajId traj, uint32_t layer, uint32_t pages, const Visitor& fn) const {
    std::vector<Extent> ext;
    {
      std::lock_guard<std::mutex> lock(mu_);
      auto it = layers_.find({traj, layer});
      if (it != layers_.end()) ext = it->second;
    }
    if (ext.empty()) return pages == 0 ? Status::OK() : Status::NotFound("no host copy");
    uint32_t next = 0;
    for (const Extent& e : ext) {
    if (next >= pages) break;
    if (e.first != next) return Status::NotFound("host copy has a hole");
    const uint32_t n = std::min(e.pages, pages - next);
    Status s = fn(next, n, base_ + e.a.offset);
    if (!s.ok()) return s;
    next += n;
  }
  return next >= pages ? Status::OK() : Status::NotFound("host copy is short");
}

void HostTier::Free(TrajId traj, uint32_t layer) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = layers_.find({traj, layer});
  if (it == layers_.end()) return;
  for (const Extent& e : it->second) (void)alloc_.Free(e.a);
  layers_.erase(it);
}

}
