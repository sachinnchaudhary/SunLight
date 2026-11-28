#include "trajectory/tier/mover.h"

#include <cstring>


namespace sunlight::trajectory {

Mover::Mover(KvLayout layout, DeviceKv* dev, std::vector<HostTier*> hosts, store::DiskBackend* disk,
             std::vector<DeviceKv*> peers)
    : layout_(layout), dev_(dev), hosts_(std::move(hosts)), peers_(std::move(peers)), disk_(disk) {}

Mover::~Mover() {
  if (staging_.capacity() > 0) dev_->Unpin(staging_.data());
}

std::string Mover::DiskKey(TrajId traj, uint32_t layer) {
  return "traj/" + std::to_string(traj) + "/l" + std::to_string(layer);
}

uint8_t* Mover::Staging(size_t len) {
  if (len > staging_.capacity()) {  // rare: grows to the largest layer, then stays
    if (staging_.capacity() > 0) dev_->Unpin(staging_.data());
    staging_.reserve(len);
    dev_->Pin(staging_.data(), staging_.capacity());
  }
  staging_.resize(len);  // within capacity: the pinned pointer stays put
  return staging_.data();
}

Status Mover::Run(const Action& a) {
  HostTier* host = hosts_[a.arena];
  if (a.kind == ActionKind::kFree) return Free(a.chunk, a.from, host);
  if (a.from == Tier::kHbm && a.to == Tier::kHost) return HbmToHost(a.chunk, host);
  if (a.from == Tier::kHost && a.to == Tier::kDisk) return HostToDisk(a.chunk, host);
  return ToHbm(a, host);
}

Status Mover::Free(const ChunkKey& c, Tier tier, HostTier* host) {
  switch (tier) {
    case Tier::kHbm:
      dev_->Release(c.traj, c.layer);
      break;
    case Tier::kHost:
      host->Free(c.traj, c.layer);
      break;
    case Tier::kDisk:
      if (disk_ != nullptr) (void)disk_->Remove(DiskKey(c.traj, c.layer));  // already gone is fine
      break;
  }
  return Status::OK();
}

// Write-through: GPU pages land straight in their arena slot, no staging.
Status Mover::HbmToHost(const ChunkKey& c, HostTier* host) {
  uint8_t* dst = nullptr;
  Status s = host->Reserve(c, &dst);
  return s.ok() ? dev_->CopyOut(c, dst) : s;
}

// Demotion: the whole layer gathered into one object (one SSD write).
Status Mover::HostToDisk(const ChunkKey& c, HostTier* host) {
  if (disk_ == nullptr) return Status::NotFound("no SSD tier");
  const uint64_t pb = layout_.PageBytes();
  uint8_t* buf = Staging(uint64_t{c.num_pages} * pb);
  Status s = host->Visit(c.traj, c.layer, c.num_pages,
                          [&](uint32_t first, uint32_t pages, const uint8_t* src) {
                            std::memcpy(buf + uint64_t{first} * pb, src, uint64_t{pages} * pb);
                            return Status::OK();
                          });
  if (!s.ok()) return s;
  const std::string key = DiskKey(c.traj, c.layer);
  (void)disk_->Remove(key);  // a stale copy from before an append
  return disk_->Write(key, buf, staging_.size());
}

// Restore: queue every piece of the layer, then FinishIn marks it ready and
// waits. From host: straight out of the arena; from SSD: via pinned staging.
Status Mover::ToHbm(const Action& a, HostTier* host) {
  const ChunkKey& c = a.chunk;
  Status s;
  if (a.from == Tier::kHbm) {  // another GPU's HBM
    s = a.from_gpu < peers_.size() && peers_[a.from_gpu] != nullptr
            ? dev_->CopyPeer(c, *peers_[a.from_gpu])
            : Status::NotFound("no such peer GPU");
  } else if (a.from == Tier::kHost) {
    s = host->Visit(c.traj, c.layer, c.num_pages,
                     [&](uint32_t first, uint32_t pages, const uint8_t* src) {
                       return dev_->CopyIn({c.traj, c.layer, first, pages}, src);
                     });
  } else {  // SSD
    uint8_t* buf = Staging(uint64_t{c.num_pages} * layout_.PageBytes());
    size_t got = 0;
    s = disk_->Read(DiskKey(c.traj, c.layer), buf, staging_.size(), &got);
    if (s.ok() && got != staging_.size()) s = Status::Internal("SSD copy has the wrong size");
    if (s.ok()) s = dev_->CopyIn(c, buf);
  }
  // Even after a failure: queued copies may still read the source.
  Status f = dev_->FinishIn(c.traj, c.layer);
  return s.ok() ? f : s;
}

}  // namespace sunlight::trajectory
