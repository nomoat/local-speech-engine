#pragma once
#include <openssl/sha.h>
#define CC_SHA256_DIGEST_LENGTH 32
typedef unsigned CC_LONG;
inline unsigned char* CC_SHA256(const void* p, size_t n, unsigned char* o) {
    return SHA256(static_cast<const unsigned char*>(p), n, o);
}
