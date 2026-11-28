#pragma once
#include <memory>
#include <string>
#include "common/status.h"
#include "trajectory/node/wire.h"


namespace sunlight::trajectory::node {
    std::string ChannelName(const std::string& node, uint32_t client);

    class Segment {
        public:
        static Status Create(const std::string& name, std::unique_ptr<Segment>* out);
        static Status Open(const std::string& name, std::unique_ptr<Segment>* out);

        ~Segment();
        Segment(const Segment&) = delete;
        Segment& operator = (const Segment&) = delete;

        Channel* get() const {return chan_; }

        private:
        Segment(std::string name, Channel* chan, bool owner)
        : name_(std::move(name)), chan_(chan), owner_(owner) {}

        std::string name_;
        Channel* chan_;
        bool owner_;
    };
}

