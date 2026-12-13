// Compile with clang -fobjc-arc -framework Foundation -framework Metal.
// Optionally pipe in frame intervals in milliseconds for a local replay.
#import "../../../hook/fsr4_activity.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    FSR4Window w = {};
    uint64_t t = 1000000000;
    for (int i = 0; i <= 100; ++i) {
        fsr4_window_add(&w, t, t, i % 4 == 0 ? 2000000 : 0);
        t += 20000000;
    }
    assert(w.frameNs == 20000000 && w.gpuNs == 2000000);
    fsr4_window_add(&w, t + 345000000, 0, 0);
    assert(w.frameNs == 20000000 && w.gpuNs == 2000000);
    t += 345000000;
    for (int i = 0; i < 30; ++i) {
        t += 25000000;
        fsr4_window_add(&w, t, t, i % 2 ? 1000000 : 2000000);
    }
    assert(w.frameNs == 25000000 && w.gpuNs == 1500000);
    fsr4_window_add(&w, t + 2000000000, 0, 0);
    assert(!w.frameNs && !w.gpuNs);

    w = (FSR4Window){};
    double ms;
    while (scanf("%lf", &ms) == 1) {
        t += (uint64_t)(ms * 1e6);
        fsr4_window_add(&w,t,0,0);
    }
    if (w.frameNs) {
        printf("Last second: %.2f FPS", 1e9/w.frameNs);
        fsr4_window_add(&w,t + 365000000,0,0);
        printf(", after 365 ms gap: %.2f FPS\n", 1e9/w.frameNs);
    }
}
