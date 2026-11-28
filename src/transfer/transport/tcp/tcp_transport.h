#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "transfer/transport/transport.h"

namespace sunlight::transfer {

struct TcpTransportConfig {
  std::string listen_host = "127.0.0.1"; 
  uint16_t listen_port = 0;               
  size_t num_workers = 2;                 
  int io_timeout_ms = 5000;              
};

class TcpTransport final : public Transport {
 public:
  explicit TcpTransport(TcpTransportConfig config = {});
  ~TcpTransport() override;

  TcpTransport(const TcpTransport&) = delete;
  TcpTransport& operator=(const TcpTransport&) = delete;

  const char* name() const override { return "tcp"; }
  size_t preferred_slice_size() const override { return SIZE_MAX; }  // no slicing
  Status Start(const TransportContext& ctx) override;
  Status SubmitSlices(const std::vector<Slice*>& slices) override;

  uint16_t port() const { return port_; }

 private:
  //client side 
  void WorkerLoop();
  bool Execute(Slice* slice, std::unordered_map<std::string, int>* conns);
  static bool DoRequest(int fd, const Slice& slice);
  Status ResolveEndpoint(const std::string& segment, std::string* endpoint);
  void ForgetEndpoint(const std::string& segment);
  int Connect(const std::string& endpoint) const;

  //server side 
  void AcceptLoop();
  void ServeConnection(int fd);
  bool ServeOne(int fd);

  TcpTransportConfig config_;
  const LocalSegment* local_ = nullptr;
  metadata::MetadataStore* store_ = nullptr;
  std::string rpc_key_;

  // client work queue (same pattern as LocalTransport)
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Slice*> queue_;
  bool stopping_ = false;
  std::vector<std::thread> workers_;

  // segment name -> "host:port" cache
  std::mutex endpoints_mu_;
  std::unordered_map<std::string, std::string> endpoints_;

  // server
  int listen_fd_ = -1;
  uint16_t port_ = 0;
  std::thread accept_thread_;
  std::mutex conns_mu_;  
  bool server_stopping_ = false;
  std::vector<int> server_fds_;
  std::vector<std::thread> server_threads_;
};

} 
