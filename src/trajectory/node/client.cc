#include "trajectory/node/client.h"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace sunlight::trajectory::node {

Status NodeClient::Connect(const std::string& node, uint32_t id, std::unique_ptr<NodeClient>* out,
                           uint64_t timeout_ms) {
  std::unique_ptr<Segment> seg;
  Status s = Segment::Open(ChannelName(node, id), &seg);
  if (!s.ok()) return s;
  std::unique_ptr<NodeClient> c(new NodeClient(std::move(seg), timeout_ms));
  Channel* ch = c->seg_->get();
  Reply old_reply;
  Note old_note;
  while (ch->replies.Pop(&old_reply)) {
  }  // answers and notices meant for a previous process on this id
  while (ch->notes.Pop(&old_note)) {
  }
  ch->client_beat_ms.store(NowMs());
  c->beat_ = std::thread(&NodeClient::Beat, c.get());
  *out = std::move(c);
  return Status::OK();
}

NodeClient::~NodeClient() {
  stop_ = true;
  if (beat_.joinable()) beat_.join();
}

void NodeClient::Beat() {
  while (!stop_.load(std::memory_order_relaxed)) {
    seg_->get()->client_beat_ms.store(NowMs(), std::memory_order_relaxed);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
}

bool NodeClient::DaemonAlive() const {
  const uint64_t beat = seg_->get()->daemon_beat_ms.load(std::memory_order_relaxed);
  return beat != 0 && NowMs() <= beat + timeout_ms_;
}

Status NodeClient::Call(Request& rq, Reply* rp) {
  Channel* ch = seg_->get();
  rq.seq = ++seq_;
  const uint64_t start = NowMs();
  while (!ch->requests.Push(rq)) {
    if (!DaemonAlive() && NowMs() > start + timeout_ms_) {
      return Status::TransportError("node daemon not responding");
    }
    std::this_thread::yield();
  }
  for (uint32_t spins = 0;; ++spins) {
    if (ch->replies.Pop(rp) && rp->seq == rq.seq) break;
    if (!DaemonAlive() && NowMs() > start + timeout_ms_) {
      return Status::TransportError("node daemon not responding");
    }
    if (spins < 100000) {
      std::this_thread::yield();  // replies take microseconds: do not sleep through one
    } else {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }
  return rp->code == StatusCode::kOk ? Status::OK() : Status(rp->code, rp->msg);
}

Status NodeClient::Open(TrajId id, uint64_t tokens, const std::vector<BlockId>& prefix, uint32_t gpu) {
  if (prefix.size() > kMaxIds) return Status::InvalidArgument("prefix chain too long");
  Request rq;
  rq.op = Op::kOpen;
  rq.traj = id;
  rq.value = tokens;
  rq.gpu = gpu;
  rq.count = static_cast<uint32_t>(prefix.size());
  std::copy(prefix.begin(), prefix.end(), rq.ids);
  Reply rp;
  return Call(rq, &rp);
}

Status NodeClient::Append(TrajId id, uint64_t tokens) {
  Request rq;
  rq.op = Op::kAppend;
  rq.traj = id;
  rq.value = tokens;
  Reply rp;
  return Call(rq, &rp);
}

Status NodeClient::RecordTokens(TrajId id, const std::vector<int32_t>& ids) {
  for (size_t at = 0; at < ids.size(); at += kMaxTokens) {
    Request rq;
    rq.op = Op::kRecordTokens;
    rq.traj = id;
    rq.count = static_cast<uint32_t>(std::min<size_t>(kMaxTokens, ids.size() - at));
    std::copy_n(ids.begin() + static_cast<std::ptrdiff_t>(at), rq.count, rq.tokens);
    Reply rp;
    Status s = Call(rq, &rp);
    if (!s.ok()) return s;
  }
  return Status::OK();
}

Status NodeClient::Seal(TrajId id) {
  Request rq;
  rq.op = Op::kSeal;
  rq.traj = id;
  Reply rp;
  return Call(rq, &rp);
}

Status NodeClient::OpenGroup(TrajId prompt, uint64_t prompt_tokens, const std::vector<TrajId>& members,
                             uint32_t gpu) {
  if (members.size() > kMaxIds) return Status::InvalidArgument("too many group members");
  Request rq;
  rq.op = Op::kOpenGroup;
  rq.traj = prompt;
  rq.value = prompt_tokens;
  rq.gpu = gpu;
  rq.count = static_cast<uint32_t>(members.size());
  std::copy(members.begin(), members.end(), rq.ids);
  Reply rp;
  return Call(rq, &rp);
}

Status NodeClient::Pause(TrajId id, const std::vector<uint8_t>* fence) {
  Request rq;
  rq.op = Op::kPause;
  rq.traj = id;
  if (fence != nullptr) {
    if (fence->size() > sizeof(rq.tokens)) return Status::InvalidArgument("fence handle too large");
    rq.count = static_cast<uint32_t>(fence->size());
    std::memcpy(rq.tokens, fence->data(), fence->size());
  }
  Reply rp;
  return Call(rq, &rp);
}

Status NodeClient::Resume(TrajId id, uint32_t gpu, uint64_t new_tokens) {
  Request rq;
  rq.op = Op::kResume;
  rq.traj = id;
  rq.gpu = gpu;
  rq.value = new_tokens;
  Reply rp;
  return Call(rq, &rp);
}

Status NodeClient::Finish(TrajId id, std::vector<VersionSpan>* spans) {
  Request rq;
  rq.op = Op::kFinish;
  rq.traj = id;
  Reply rp;
  Status s = Call(rq, &rp);
  if (s.ok() && spans != nullptr) spans->assign(rp.spans, rp.spans + rp.count);
  return s;
}

Status NodeClient::SetWeightVersion(uint64_t v, std::vector<TrajId>* stale, uint32_t gpu) {
  Request rq;
  rq.op = Op::kSetWeightVersion;
  rq.value = v;
  rq.gpu = gpu;
  Reply rp;
  Status s = Call(rq, &rp);
  if (s.ok() && stale != nullptr) stale->assign(rp.ids, rp.ids + rp.count);
  return s;
}

Status NodeClient::Recompute(TrajId id, uint64_t* from_token, uint32_t gpu) {
  Request rq;
  rq.op = Op::kRecompute;
  rq.traj = id;
  rq.gpu = gpu;
  Reply rp;
  Status s = Call(rq, &rp);
  if (s.ok() && from_token != nullptr) *from_token = rp.value;
  return s;
}

Status NodeClient::Place(TrajId id, uint64_t new_tokens, uint32_t* gpu, bool* cold) {
  Request rq;
  rq.op = Op::kPlace;
  rq.traj = id;
  rq.value = new_tokens;
  Reply rp;
  Status s = Call(rq, &rp);
  if (s.ok()) {
    *gpu = static_cast<uint32_t>(rp.value);
    *cold = rp.count == 1;
  }
  return s;
}

Status NodeClient::Query(TrajId id, Info* info) {
  Request rq;
  rq.op = Op::kQuery;
  rq.traj = id;
  Reply rp;
  Status s = Call(rq, &rp);
  info->state = rp.state;
  info->gpu = rp.gpu;
  info->needs_recompute = rp.needs_recompute != 0;
  return s;
}

Status NodeClient::Attach(uint32_t gpu, uint32_t slots, std::vector<uint8_t>* pool_handle) {
  Request rq;
  rq.op = Op::kAttach;
  rq.gpu = gpu;
  rq.value = slots;
  Reply rp;
  Status s = Call(rq, &rp);
  if (s.ok()) {
    const auto* b = reinterpret_cast<const uint8_t*>(rp.ids);
    pool_handle->assign(b, b + rp.count);
  }
  return s;
}

Status NodeClient::Slots(TrajId id, std::vector<uint32_t>* table) {
  table->clear();
  for (;;) {
    Request rq;
    rq.op = Op::kSlots;
    rq.traj = id;
    rq.value = table->size();
    Reply rp;
    Status s = Call(rq, &rp);
    if (!s.ok()) return s;
    table->insert(table->end(), rp.ids, rp.ids + rp.count);
    if (rp.count == 0 || table->size() >= rp.value) return Status::OK();
  }
}

Status NodeClient::EventHandle(uint32_t gpu, uint32_t i, std::vector<uint8_t>* handle) {
  Request rq;
  rq.op = Op::kEventHandle;
  rq.gpu = gpu;
  rq.value = i;
  Reply rp;
  Status s = Call(rq, &rp);
  if (s.ok()) {
    const auto* b = reinterpret_cast<const uint8_t*>(rp.ids);
    handle->assign(b, b + rp.count);
  }
  return s;
}

bool NodeClient::NextNote(Note* note) { return seg_->get()->notes.Pop(note); }

Status NodeClient::Handoff(TrajId id, const std::vector<uint8_t>* fence, uint32_t* gpu) {
  Request rq;
  rq.op = Op::kHandoff;
  rq.traj = id;
  if (fence != nullptr) {
    if (fence->size() > sizeof(rq.tokens)) return Status::InvalidArgument("fence handle too large");
    rq.count = static_cast<uint32_t>(fence->size());
    std::memcpy(rq.tokens, fence->data(), fence->size());
  }
  Reply rp;
  Status s = Call(rq, &rp);
  if (gpu != nullptr) *gpu = rp.gpu;
  return s;
}

}  // namespace sunlight::trajectory::node
