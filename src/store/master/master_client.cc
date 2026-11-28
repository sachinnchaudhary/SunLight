#include "store/master/master_client.h"

#include "store/master/master_codec.h"
#include "store/rpc/rpc.h"

namespace sunlight::store {

using rpc::Json;

MasterClient::MasterClient(const std::string& endpoint, int timeout_ms)
    : rpc_(std::make_unique<rpc::RpcClient>(endpoint, timeout_ms)) {}

MasterClient::~MasterClient() = default;

Status MasterClient::Ping() { return rpc_->Call("Ping", Json::object(), nullptr); }

Status MasterClient::MountSegment(const std::string& name, uint64_t base, uint64_t size) {
  return rpc_->Call("MountSegment", {{"name", name}, {"base", base}, {"size", size}}, nullptr);
}

Status MasterClient::UnmountSegment(const std::string& name) {
  return rpc_->Call("UnmountSegment", {{"name", name}}, nullptr);
}

Status MasterClient::Heartbeat(const std::string& name) {
  return rpc_->Call("Heartbeat", {{"name", name}}, nullptr);
}

Status MasterClient::PutStart(const ObjectKey& key, uint64_t size, const ReplicateConfig& config,
                              std::vector<ReplicaDesc>* replicas) {
  Json r;
  Status s = rpc_->Call(
      "PutStart", {{"key", key}, {"size", size}, {"config", codec::ConfigToJson(config)}}, &r);
  if (s.ok()) *replicas = codec::ReplicasFromJson(r);
  return s;
}

Status MasterClient::PutEnd(const ObjectKey& key) {
  return rpc_->Call("PutEnd", {{"key", key}}, nullptr);
}

Status MasterClient::PutRevoke(const ObjectKey& key) {
  return rpc_->Call("PutRevoke", {{"key", key}}, nullptr);
}

Status MasterClient::GetReplicaList(const ObjectKey& key, std::vector<ReplicaDesc>* replicas) {
  Json r;
  Status s = rpc_->Call("GetReplicaList", {{"key", key}}, &r);
  if (s.ok()) *replicas = codec::ReplicasFromJson(r);
  return s;
}

bool MasterClient::Exist(const ObjectKey& key) {
  Json r;
  return rpc_->Call("Exist", {{"key", key}}, &r).ok() && r.is_boolean() && r.get<bool>();
}

Status MasterClient::Remove(const ObjectKey& key, bool force) {
  return rpc_->Call("Remove", {{"key", key}, {"force", force}}, nullptr);
}

Status MasterClient::DiskHeartbeat(const std::string& owner, size_t max_tasks, DiskTasks* tasks) {
  Json r;
  Status s = rpc_->Call("DiskHeartbeat", {{"owner", owner}, {"max", max_tasks}}, &r);
  if (s.ok()) *tasks = codec::TasksFromJson(r);
  return s;
}

Status MasterClient::NotifyOffloaded(const std::string& owner, const std::vector<ObjectKey>& keys,
                                     const std::vector<uint64_t>& sizes, bool recovery) {
  return rpc_->Call("NotifyOffloaded",
                    {{"owner", owner}, {"keys", keys}, {"sizes", sizes}, {"recovery", recovery}},
                    nullptr);
}

Status MasterClient::DiskEvicted(const std::string& owner, const std::vector<ObjectKey>& keys) {
  return rpc_->Call("DiskEvicted", {{"owner", owner}, {"keys", keys}}, nullptr);
}

Status MasterClient::RemoveAll(size_t* removed) {
  Json r;
  Status s = rpc_->Call("RemoveAll", Json::object(), &r);
  if (s.ok()) *removed = r.get<size_t>();
  return s;
}

Status MasterClient::GetStats(MasterService::Stats* st) {
  Json r;
  Status s = rpc_->Call("GetStats", Json::object(), &r);
  if (!s.ok()) return s;
  st->segments = r.at("segments");
  st->objects = r.at("objects");
  st->capacity = r.at("capacity");
  st->used = r.at("used");
  st->evicted_total = r.at("evicted_total");
  st->on_disk = r.value("on_disk", size_t{0});
  st->memory_only_evictions = r.value("memory_only_evictions", size_t{0});
  return Status::OK();
}

}  // namespace sunlight::store
