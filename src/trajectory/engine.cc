#include "trajectory/engine.h"

#include <utility>

namespace sunlight::trajectory {

TrajectoryEngine::TrajectoryEngine(EngineConfig config)
    : config_(std::move(config)), policy_(config_.policy) {}

TrajectoryEngine::~TrajectoryEngine() = default;

Status TrajectoryEngine::Create(EngineConfig config, const DeviceFactory& make_device,
                                std::unique_ptr<TrajectoryEngine>* out) {
  config.policy.ssd = !config.disk.path.empty();
  std::unique_ptr<TrajectoryEngine> e(new TrajectoryEngine(std::move(config)));
  const EngineConfig& c = e->config_;

  e->host_ = std::make_unique<HostTier>(c.policy.host_budget, c.policy.layout.PageBytes(), c.host_numa);
  if (e->host_->base() == nullptr) return Status::ResourceExhausted("host arena allocation failed");
  Status s;
  if (!c.disk.path.empty()) {
    e->disk_ = store::MakeDiskBackend(c.disk);
    if (e->disk_ == nullptr) return Status::InvalidArgument("unknown disk backend: " + c.disk.backend);
    s = e->disk_->Open();
    if (!s.ok()) return s;
  }
  s = make_device(e->host_.get(), &e->device_);
  if (!s.ok()) return s;

  // One Mover per lane: each has its own staging buffer.
  e->down_ = std::make_unique<Mover>(c.policy.layout, e->device_.get(),
                                     std::vector<HostTier*>{e->host_.get()}, e->disk_.get());
  e->up_ = std::make_unique<Mover>(c.policy.layout, e->device_.get(),
                                   std::vector<HostTier*>{e->host_.get()}, e->disk_.get());
  e->pipeline_ = std::make_unique<Pipeline>(e->down_.get(), e->up_.get());
  *out = std::move(e);
  return Status::OK();
}

Status TrajectoryEngine::After(Status s) {
  Tick();
  return s;
}

// New KV past the HBM budget: free parked sessions' clean layers.
Status TrajectoryEngine::FitHbm(Status s) {
  const uint64_t used = policy_.stats().hbm_used[0], budget = config_.policy.hbm_budget;
  if (s.ok() && used > budget) policy_.ReclaimHbm(0, used - budget);
  return After(s);
}

Status TrajectoryEngine::Open(TrajId id, uint64_t tokens, const std::vector<BlockId>& prefix) {
  return FitHbm(policy_.Open(id, tokens, prefix));
}

Status TrajectoryEngine::Append(TrajId id, uint64_t tokens) {
  return FitHbm(policy_.Append(id, tokens));
}

Status TrajectoryEngine::Pause(TrajId id, void* kv_written) {
  if (kv_written != nullptr) {
    Status s = device_->FenceWrites(kv_written);  // before any write-through is queued
    if (!s.ok()) return s;
  }
  return After(policy_.Pause(id));
}
Status TrajectoryEngine::Resume(TrajId id) { return After(policy_.Resume(id)); }
Status TrajectoryEngine::Finish(TrajId id, std::vector<VersionSpan>* spans) {
  return After(policy_.Finish(id, spans));
}

size_t TrajectoryEngine::Tick(bool wait) {
  size_t finished = 0;
  for (;;) {
    pipeline_->Submit(policy_.Pump());
    std::vector<Pipeline::Done> done = pipeline_->Poll(wait);
    if (done.empty()) return finished;
    for (const Pipeline::Done& d : done) policy_.OnCopyDone(d.action, d.ok);
    finished += done.size();
    wait = false;  // one wait per call; then just hand out the follow-up work
  }
}

void TrajectoryEngine::WaitIdle() {
  while (Tick(/*wait=*/true) > 0 || pipeline_->inflight() > 0) {
  }
}

}
