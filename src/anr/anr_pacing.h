// SPDX-License-Identifier: MIT
// Decides when the three frames of an ANR 3x cycle appear on screen.
//
// Every frame gets an absolute display time: the moment it represents in the
// game plus one shared delay. The spacing on screen then follows the game even
// when its frame rate changes, and one late frame does not push back the next.
// Pure arithmetic on host time in seconds, without Metal, so tests can drive it.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace anr {

class PresentPacer {
public:
    static constexpr unsigned kFrames = 3;  // t=1/3, t=2/3 and the rendered frame
    using Targets = std::array<double, kFrames>;

    void reset() { *this = PresentPacer{}; }

    // Call once per rendered frame, when its interpolation is encoded.
    Targets next(double arrival) {
        const double interval = arrival - lastArrival_;
        const bool continues = lastArrival_ > 0.0 && interval >= kShortest && interval <= kLongest;
        lastArrival_ = arrival;
        if (!continues) {
            // First frame or a pause. Show this cycle evenly from now on.
            const double typical = intervals_ ? median() : kDefaultInterval;
            restart(typical);
            return remember(arrival - typical, typical);
        }
        history_[intervals_++ % kWindow] = interval;
        const double typical = median();
        if (interval > kHitch * typical) {
            // A hitch is not a new frame rate. Resume at the usual spacing
            // instead of stretching this cycle over the whole pause.
            restart(typical);
            return remember(arrival - typical, typical);
        }
        // The first generated frame exists only after the rendered one arrives,
        // which is 2/3 of an interval later than the moment it represents.
        const double needed = interval * 2.0 / 3.0 + lead_;
        delay_ += (needed - delay_) * (needed > delay_ ? kDelayRise : kDelayFall);
        return remember(arrival - interval, interval);
    }

    // The GPU finished the generated frames of the cycle that arrived then.
    // Games queue work ahead of the GPU, so this can take a whole frame.
    void ready(double arrival, double finished) {
        const double took = finished - arrival;
        if (!(took >= 0.0) || took > kLongest) return;
        readiness_[readyCount_++ % kWindow] = took;
        // Cover most cycles without letting a single slow one add latency.
        const unsigned count = std::min(readyCount_, kWindow);
        std::array<double, kWindow> sorted = readiness_;
        std::sort(sorted.begin(), sorted.begin() + count);
        lead_ = std::min(sorted[(count - 1) * 3 / 4] + kMargin, kMaximumLead * median());
    }

    double lead() const { return lead_; }

private:
    static constexpr unsigned kWindow = 9;
    static constexpr double kShortest = 1.0 / 500.0;
    static constexpr double kLongest = 0.25;
    static constexpr double kDefaultInterval = 1.0 / 60.0;
    static constexpr double kHitch = 2.5;
    static constexpr double kDelayRise = 0.5, kDelayFall = 0.05;
    static constexpr double kMargin = 0.001;       // seconds
    // Longer leads hold every drawable of the layer and stall the game.
    static constexpr double kMaximumLead = 1.0;    // rendered frames

    std::array<double, kWindow> history_{}, readiness_{};
    unsigned intervals_ = 0, readyCount_ = 0;
    double lastArrival_ = 0.0, lastTarget_ = 0.0;
    double delay_ = 0.0, lead_ = kMargin;

    double median() const {
        const unsigned count = std::min(intervals_, kWindow);
        if (!count) return kDefaultInterval;
        std::array<double, kWindow> sorted = history_;
        std::sort(sorted.begin(), sorted.begin() + count);
        return sorted[count / 2];
    }

    void restart(double interval) { delay_ = interval * 2.0 / 3.0 + lead_; }

    Targets remember(double from, double interval) {
        Targets targets;
        for (unsigned i = 0; i < kFrames; ++i) {
            targets[i] = from + interval * (i + 1) / kFrames + delay_;
            // Catching up may shorten a gap, but never to a burst.
            targets[i] = std::max(targets[i], lastTarget_ + interval / kFrames * 0.5);
            lastTarget_ = targets[i];
        }
        return targets;
    }
};

}  // namespace anr
