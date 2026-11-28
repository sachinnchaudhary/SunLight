#include "store/master/master_server.h"

#include "store/master/master_codec.h"
#include "store/rpc/rpc.h"

namespace sunlight::store {

using rpc::Json;

MasterServer::MasterServer(MasterService* master) : master_(master) {}

MasterServer::~MasterServer() { Stop(); }

uint16_t MasterServer::port() const { return server_ ? server_->port() : 0; }

void MasterServer::Stop() {
  if (server_) server_->Stop();
}

Status MasterServer::Start(const std::string& host, uint16_t port) {
  if (server_) return Status::AlreadyExists("master server already started");
  host_ = host;
  server_ = std::make_unique<rpc::RpcServer>();
  MasterService* m = master_;

  // method name -> call into the MasterService. `at()` throws on a missing
  // argument; the RPC layer turns that into InvalidArgument.
  auto handler = [m](const std::string& method, const Json& a, Status* st) -> Json {
    if (method == "Ping") return Json::object();
    if (method == "MountSegment") {
      *st = m->MountSegment(a.at("name").get<std::string>(), a.at("base").get<uint64_t>(), a.at("size").get<uint64_t>());
      return nullptr;
    }
    if (method == "UnmountSegment") {
      *st = m->UnmountSegment(a.at("name").get<std::string>());
      return nullptr;
    }
    if (method == "DiskHeartbeat") {
      DiskTasks t;
      *st = m->DiskHeartbeat(a.at("owner").get<std::string>(), a.at("max").get<size_t>(), &t);
      return codec::TasksToJson(t);
    }
    if (method == "NotifyOffloaded") {
      *st = m->NotifyOffloaded(a.at("owner").get<std::string>(),
                               a.at("keys").get<std::vector<std::string>>(),
                               a.at("sizes").get<std::vector<uint64_t>>(), a.value("recovery", false));
      return nullptr;
    }
    if (method == "DiskEvicted") {
      *st = m->DiskEvicted(a.at("owner").get<std::string>(),
                           a.at("keys").get<std::vector<std::string>>());
      return nullptr;
    }
    if (method == "Heartbeat") {
      *st = m->Heartbeat(a.at("name").get<std::string>());
      return nullptr;
    }
    if (method == "PutStart") {
      std::vector<ReplicaDesc> reps;
      *st = m->PutStart(a.at("key").get<std::string>(), a.at("size").get<uint64_t>(), codec::ConfigFromJson(a.at("config")), &reps);
      return codec::ReplicasToJson(reps);
    }
    if (method == "PutEnd") {
      *st = m->PutEnd(a.at("key").get<std::string>());
      return nullptr;
    }
    if (method == "PutRevoke") {
      *st = m->PutRevoke(a.at("key").get<std::string>());
      return nullptr;
    }
    if (method == "GetReplicaList") {
      std::vector<ReplicaDesc> reps;
      *st = m->GetReplicaList(a.at("key").get<std::string>(), &reps);
      return codec::ReplicasToJson(reps);
    }
    if (method == "Exist") return m->Exist(a.at("key").get<std::string>());
    if (method == "Remove") {
      *st = m->Remove(a.at("key").get<std::string>(), a.value("force", false));
      return nullptr;
    }
    if (method == "RemoveAll") return m->RemoveAll();
    if (method == "GetStats") {
      const auto s = m->GetStats();
      return {{"segments", s.segments},
              {"objects", s.objects},
              {"capacity", s.capacity},
              {"used", s.used},
              {"evicted_total", s.evicted_total},
              {"on_disk", s.on_disk},
              {"memory_only_evictions", s.memory_only_evictions}};
    }
    *st = Status::InvalidArgument("unknown method: " + method);
    return nullptr;
  };
  Status s = server_->Start(host, port, handler);
  if (!s.ok()) server_.reset();
  return s;
}

}  // namespace sunlight::store
