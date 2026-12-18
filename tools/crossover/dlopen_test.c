#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: dlopen_test <binary>\n");
        return 2;
    }
    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 1;
    }
    if (argc > 2 && !strcmp(argv[2], "--require-hook") && !dlsym(h, "fsr4_live_get_profile")) {
        fprintf(stderr, "hook missing: %s\n", dlerror());
        return 1;
    }
    printf("dlopen ok\n");
    return 0;
}
