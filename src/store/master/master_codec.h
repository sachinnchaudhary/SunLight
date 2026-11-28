#pragma once

// JSON <-> store types, shared by MasterServer and MasterClient.
// Internal header (exposes nlohmann::json): include only from .cc files.

#include <vector>

#include <nlohmann/json.hpp>

#include "store/types.h"

namespace sunlight::store::codec {

inline nlohmann::json ConfigToJson(const ReplicateConfig& c) {
  return {{"replica_num", c.replica_num},
          {"soft_pin", c.soft_pin},
          {"hard_pin", c.hard_pin},
          {"preferred_segment", c.preferred_segment}};
}

inline ReplicateConfig ConfigFromJson(const nlohmann::json& j) {
  ReplicateConfig c;
  c.replica_num = j.value("replica_num", c.replica_num);
  c.soft_pin = j.value("soft_pin", c.soft_pin);
  c.hard_pin = j.value("hard_pin", c.hard_pin);
  c.preferred_segment = j.value("preferred_segment", c.preferred_segment);
  return c;
}

inline nlohmann::json ReplicasToJson(const std::vector<ReplicaDesc>& reps) {
  nlohmann::json a = nlohmann::json::array();
  for (const auto& r : reps) {
    a.push_back({{"segment", r.segment},
                 {"addr", r.addr},
                 {"size", r.size},
                 {"kind", static_cast<int>(r.kind)}});
  }
  return a;
}

inline std::vector<ReplicaDesc> ReplicasFromJson(const nlohmann::json& a) {
  std::vector<ReplicaDesc> out;
  for (const auto& r : a) {
    out.push_back({r.at("segment").get<std::string>(), r.at("addr").get<uint64_t>(),
                   r.at("size").get<uint64_t>(),
                   static_cast<ReplicaKind>(r.value("kind", 0))});
  }
  return out;
}

inline nlohmann::json TasksToJson(const DiskTasks& t) {
  nlohmann::json off = nlohmann::json::array();
  for (const auto& o : t.offload) off.push_back({{"key", o.key}, {"addr", o.addr}, {"size", o.size}});
  return {{"offload", off}, {"drop", t.drop}};
}

inline DiskTasks TasksFromJson(const nlohmann::json& j) {
  DiskTasks t;
  for (const auto& o : j.at("offload")) {
    t.offload.push_back({o.at("key").get<std::string>(), o.at("addr").get<uint64_t>(),
                         o.at("size").get<uint64_t>()});
  }
  t.drop = j.at("drop").get<std::vector<std::string>>();
  return t;
}

}  // namespace sunlight::store::codec
