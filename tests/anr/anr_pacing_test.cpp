// SPDX-License-Identifier: MIT
// Display schedule of ANR 3x: spacing, frame rate changes, hitches and GPU delay.
#include "../../src/anr/anr_pacing.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

static void need(bool ok, const char *why) {
    if (ok) return;
    std::fprintf(stderr, "ANR pacing: %s\n", why);
    std::exit(1);
}

struct Run {
    std::vector<double> targets, content;
    // Largest difference between a gap on screen and the same gap in the game.
    double worst(size_t from) const {
        double result = 0;
        for (size_t i = from + 1; i < targets.size(); ++i)
            result = std::max(result, std::fabs((targets[i] - targets[i - 1]) - (content[i] - content[i - 1])));
        return result;
    }
};

static Run play(anr::PresentPacer &pacer, const std::vector<double> &arrivals, double gpu) {
    Run run;
    for (size_t n = 0; n < arrivals.size(); ++n) {
        const auto targets = pacer.next(arrivals[n]);
        pacer.ready(arrivals[n], arrivals[n] + gpu);
        if (!n) continue;
        for (unsigned i = 0; i < 3; ++i) {
            run.targets.push_back(targets[i]);
            run.content.push_back(arrivals[n - 1] + (arrivals[n] - arrivals[n - 1]) * (i + 1) / 3);
        }
    }
    for (size_t i = 1; i < run.targets.size(); ++i) need(run.targets[i] > run.targets[i - 1], "frames out of order");
    return run;
}

int main() {
    // A steady 30 fps game is shown at an even 90 fps.
    std::vector<double> steady;
    for (int n = 0; n < 60; ++n) steady.push_back(100.0 + n / 30.0);
    anr::PresentPacer pacer;
    auto run = play(pacer, steady, 0.004);
    need(run.worst(45) < 0.0002, "steady frames are uneven");
    // The first generated frame is due only once the GPU has finished it.
    const size_t last = run.targets.size() - 3;
    need(run.targets[last] >= steady.back() + 0.004, "scheduled before the GPU finished");
    need(run.targets[last] <= steady.back() + 0.007, "needless latency");

    // Uneven game frames keep their own rhythm on screen.
    std::vector<double> uneven{100.0};
    for (int n = 0; n < 120; ++n) uneven.push_back(uneven.back() + (n % 3 ? 0.030 : 0.036));
    pacer.reset();
    need(play(pacer, uneven, 0.004).worst(90) < 0.003, "uneven frames gained judder");

    // One slow frame must not change the spacing of the following ones.
    std::vector<double> hitch;
    for (int n = 0; n < 60; ++n) hitch.push_back(100.0 + n / 30.0 + (n >= 40 ? 0.2 : 0.0));
    pacer.reset();
    run = play(pacer, hitch, 0.004);
    need(run.worst(3 * 45) < 0.002, "a hitch disturbed later frames");
    need(run.targets.back() < hitch.back() + 1.0 / 30.0 + 0.01, "a hitch left latency behind");

    // Dropping from 60 to 30 fps settles quickly.
    std::vector<double> slower{100.0};
    for (int n = 0; n < 90; ++n) slower.push_back(slower.back() + (n < 40 ? 1.0 / 60 : 1.0 / 30));
    pacer.reset();
    need(play(pacer, slower, 0.004).worst(3 * 52) < 0.001, "slow recovery after a frame rate change");

    // A busy GPU delays the schedule, but by one rendered frame at most.
    pacer.reset();
    play(pacer, steady, 0.020);
    need(pacer.lead() > 0.020 && pacer.lead() < 0.022, "GPU delay ignored");
    play(pacer, steady, 0.200);
    need(pacer.lead() <= 1.0 / 30.0 + 1e-6, "unbounded lead would hold every drawable");

    // Broken clocks and pauses must not poison the schedule.
    pacer.ready(200.0, 199.0);
    need(std::isfinite(pacer.lead()) && pacer.lead() > 0, "negative GPU time accepted");
    const auto resumed = pacer.next(500.0);
    need(resumed[0] >= 500.0 && resumed[2] < 500.1, "pause was stretched over the next frames");
    std::puts("ANR pacing: spacing, rate changes, hitches and GPU delay passed");
    return 0;
}
