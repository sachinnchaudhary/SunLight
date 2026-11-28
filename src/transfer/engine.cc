#include "transfer/engine.h"

#include <algorithm>
#include <mutex>
#include <string>
#include <utility>

namespace sunlight::transfer {

TransferEngine::TransferEngine(std::string name, metadata::MetadataStore* store,
                               EngineConfig config)
    : config_(config), store_(store), local_(std::move(name)), segments_(store, &local_) {}

Status TransferEngine::InstallTransport(std::unique_ptr<Transport> transport) {
  if (!transport) return Status::InvalidArgument("null transport");
  Status s = transport->Start(TransportContext{&local_, store_});
  if (!s.ok()) return s;
  for (const BufferDesc& buf : local_.Describe().buffers) {  // buffers registered earlier
    s = transport->OnRegisterMemory(buf);
    if (!s.ok()) return s;
  }
  transports_.push_back(std::move(transport));
  return Status::OK();
}

Transport* TransferEngine::PickTransport(const SegmentDesc& target) const {
  for (const auto& t : transports_) {
    if (t->CanReach(target)) return t.get();
  }
  return nullptr;
}

// ---- segments ------------------------------------------------------------

Status TransferEngine::RegisterLocalMemory(void* addr, size_t length,
                                           const std::string& location,
                                           bool remote_accessible) {
  Status s = local_.RegisterBuffer(addr, length, location, remote_accessible);
  if (!s.ok()) return s;
  const BufferDesc buf{reinterpret_cast<uint64_t>(addr), length, location, remote_accessible};
  for (size_t i = 0; i < transports_.size(); ++i) {
    s = transports_[i]->OnRegisterMemory(buf);
    if (!s.ok()) {  
      for (size_t j = 0; j < i; ++j) transports_[j]->OnUnregisterMemory(buf.addr);
      local_.UnregisterBuffer(addr);
      return s;
    }
  }
  return segments_.PublishLocal();
}

Status TransferEngine::UnregisterLocalMemory(void* addr) {
  Status s = local_.UnregisterBuffer(addr);
  if (!s.ok()) return s;
  for (auto& t : transports_) t->OnUnregisterMemory(reinterpret_cast<uint64_t>(addr));
  return segments_.PublishLocal();
}

Status TransferEngine::OpenSegment(const std::string& name, SegmentID* id) {
  return segments_.OpenSegment(name, id);
}

Status TransferEngine::CloseSegment(SegmentID id) { return segments_.CloseSegment(id); }

// ---- batches -------------------------------------------------------------

Status TransferEngine::AllocateBatchID(size_t capacity, BatchID* id) {
  if (capacity == 0) return Status::InvalidArgument("batch capacity must be > 0");

  auto batch = std::make_shared<BatchDesc>();
  batch->capacity = capacity;
  batch->tasks.reserve(capacity);  // allocate up front, not on the submit path

  std::unique_lock lock(batches_mu_);
  const BatchID new_id = next_batch_id_++;
  batch->id = new_id;
  batches_.emplace(new_id, std::move(batch));
  *id = new_id;
  return Status::OK();
}

std::shared_ptr<BatchDesc> TransferEngine::FindBatch(BatchID id) const {
  std::shared_lock lock(batches_mu_);
  auto it = batches_.find(id);
  return it == batches_.end() ? nullptr : it->second;
}

Status TransferEngine::BuildTask(const TransferRequest& req, size_t index,
                                 std::unique_ptr<TransferTask>* out,
                                 Transport** out_transport) const {
  auto err = [index](const std::string& what) {
    return Status::InvalidArgument("request " + std::to_string(index) + ": " + what);
  };

  if (!local_.Contains(req.source, req.length)) {
    return err("source is not inside one registered local buffer");
  }
  std::shared_ptr<const SegmentDesc> target = segments_.GetSegment(req.target_id);
  if (!target) return err("target segment is not open");
  if (target->FindBuffer(req.target_offset, req.length) == nullptr) {
    return err("target range is not inside one registered buffer of '" + target->name + "'");
  }
  Transport* transport = PickTransport(*target);
  if (transport == nullptr) {
    return err("no installed transport can reach '" + target->name + "'");
  }
  auto task = std::make_unique<TransferTask>();
  task->request = req;
  task->target = std::move(target);

  const size_t preferred = transport->preferred_slice_size();
  const size_t slice_size = preferred != 0 ? preferred : config_.slice_size;

  const size_t n = req.length / slice_size + (req.length % slice_size != 0 ? 1 : 0);
  task->slices.resize(n);
  for (size_t i = 0; i < n; ++i) {
    const size_t offset = i * slice_size;
    Slice& s = task->slices[i];
    s.opcode = req.opcode;
    s.source = static_cast<uint8_t*>(req.source) + offset;
    s.target_addr = req.target_offset + offset;
    s.length = std::min(slice_size, req.length - offset);  // last one may be short
    s.task = task.get();
  }

  *out = std::move(task);
  *out_transport = transport;
  return Status::OK();
}

Status TransferEngine::SubmitTransfer(BatchID id,
                                      const std::vector<TransferRequest>& requests) {
  if (transports_.empty()) return Status::Internal("no transport installed");
  std::shared_ptr<BatchDesc> batch = FindBatch(id);
  if (!batch) return Status::NotFound("unknown batch id");
  if (requests.empty()) return Status::OK();

  std::vector<std::unique_ptr<TransferTask>> tasks;
  std::vector<Transport*> routes;
  tasks.reserve(requests.size());
  routes.reserve(requests.size());
  for (size_t i = 0; i < requests.size(); ++i) {
    std::unique_ptr<TransferTask> task;
    Transport* t = nullptr;
    Status s = BuildTask(requests[i], i, &task, &t);
    if (!s.ok()) return s;
    tasks.push_back(std::move(task));
    routes.push_back(t);
  }
  std::vector<std::pair<Transport*, std::vector<Slice*>>> groups;
  {
    std::lock_guard lock(batch->mu);
    if (batch->tasks.size() + tasks.size() > batch->capacity) {
      return Status::ResourceExhausted("batch capacity exceeded");
    }
    for (size_t k = 0; k < tasks.size(); ++k) {
      auto g = std::find_if(groups.begin(), groups.end(),
                            [&](const auto& p) { return p.first == routes[k]; });
      if (g == groups.end()) g = groups.insert(groups.end(), {routes[k], {}});
      for (Slice& s : tasks[k]->slices) g->second.push_back(&s);
      batch->tasks.push_back(std::move(tasks[k]));
    }
  }

  Status first_error = Status::OK();
  for (auto& [transport, slices] : groups) {
    Status s = transport->SubmitSlices(slices);
    if (!s.ok()) {
      for (Slice* slice : slices) slice->MarkFailed();
      if (first_error.ok()) first_error = s;
    }
  }
  return first_error;
}

Status TransferEngine::GetTransferStatus(BatchID id, size_t task_id,
                                         TransferStatus* status) {
  std::shared_ptr<BatchDesc> batch = FindBatch(id);
  std::lock_guard lock(batch->mu);
  if (task_id >= batch->tasks.size()) return Status::InvalidArgument("task id out of range");
  *status = batch->tasks[task_id]->Snapshot();
  return Status::OK();
}

Status TransferEngine::GetBatchTransferStatus(BatchID id, TransferStatus* status) {
  std::shared_ptr<BatchDesc> batch = FindBatch(id);
  if (!batch) return Status::NotFound("unknown batch id");

  bool any_waiting = false;
  bool any_failed = false;
  TransferStatus agg;
  {
    std::lock_guard lock(batch->mu);
    for (const auto& task : batch->tasks) {
      const TransferStatus st = task->Snapshot();
      agg.transferred_bytes += st.transferred_bytes;
      if (st.state == TransferState::kWaiting) any_waiting = true;
      if (st.state == TransferState::kFailed) any_failed = true;
    }
  }
  agg.state = any_waiting  ? TransferState::kWaiting
              : any_failed ? TransferState::kFailed
                           : TransferState::kCompleted;
  *status = agg;
  return Status::OK();
}

Status TransferEngine::FreeBatchID(BatchID id) {
  std::unique_lock lock(batches_mu_);
  auto it = batches_.find(id);
  {
    std::lock_guard batch_lock(it->second->mu);
    for (const auto& task : it->second->tasks) {
      if (!task->Done()) return Status::Busy("batch still has slices in flight");
    }
  }
  batches_.erase(it);
  return Status::OK();
}

} 