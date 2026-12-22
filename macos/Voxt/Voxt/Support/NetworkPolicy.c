// Linked into the application AND its recognizer. Apply before entering Swift or
// C++ main, including when the helper is run separately. No fallback on failure.
#include <arpa/inet.h>
#include <errno.h>
#include <sandbox.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

static int blocked(int family, const struct sockaddr *addr, socklen_t len) {
    int fd = socket(family, SOCK_STREAM, 0);
    if (fd == -1) return errno == EPERM;
    int denied = connect(fd, addr, len) == -1 && errno == EPERM;
    close(fd);
    return denied;
}

__attribute__((constructor)) static void offline_only(void) {
    // App Sandbox interferes with writing through Accessibility. Restrict
    // network operations only. This private build targets macOS, not the store.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    if (sandbox_init("(version 1)(allow default)(deny network*)", 0, NULL) != 0)
        _exit(77);
#pragma clang diagnostic pop
    umask(0077);
    // Opt-in build verification. Only try the two loopback addresses.
    if (getenv("VOXT_CHECK_NETWORK")) {
        struct sockaddr_in v4 = { .sin_len = sizeof(v4), .sin_family = AF_INET,
            .sin_port = htons(1), .sin_addr.s_addr = htonl(INADDR_LOOPBACK) };
        struct sockaddr_in6 v6 = { .sin6_len = sizeof(v6), .sin6_family = AF_INET6,
            .sin6_port = htons(1), .sin6_addr = IN6ADDR_LOOPBACK_INIT };
        _exit(blocked(AF_INET, (struct sockaddr *)&v4, sizeof(v4)) &&
              blocked(AF_INET6, (struct sockaddr *)&v6, sizeof(v6)) ? 0 : 78);
    }
}
