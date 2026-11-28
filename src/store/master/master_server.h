#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "common/status.h"
#include "store/master/master_service.h"

namespace sunlight::store {

namespace rpc {
class RpcServer;
}

// Puts a MasterService on the network. Every MasterApi call (plus RemoveAll
// and GetStats) becomes an RPC method of the same name.
class MasterServer {
 public:
  explicit MasterServer(MasterService* master);  // not owned; must outlive us
  ~MasterServer();
  MasterServer(const MasterServer&) = delete;
  MasterServer& operator=(const MasterServer&) = delete;

  Status Start(const std::string& host = "127.0.0.1", uint16_t port = 0);
  void Stop();
  uint16_t port() const;
  std::string endpoint() const { return host_ + ":" + std::to_string(port()); }

 private:
  MasterService* master_;
  std::string host_;
  std::unique_ptr<rpc::RpcServer> server_;  // pimpl: keeps JSON out of this header
};

}  // namespace sunlight::store
