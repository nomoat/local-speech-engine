#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

typedef NS_ENUM(NSInteger, LabRoute) {
    LabRouteNative, // The product CPU engine.
    LabRouteANE,    // Core ML, allowed to use the CPU and the Neural Engine.
};

// One cancellable series of measurements, without any UI. All data comes from
// local files, and nothing is ever sent.
NS_SWIFT_SENDABLE
@interface LabRun : NSObject

// The ANE candidate of this build: "segments-25" makes 25 predictions for each
// 160 ms, "state-800-masked" makes one. A build has exactly one of them.
@property(class, nonatomic, readonly) NSString *backend;

// input holds the eight data files, input.pcm and encoder.supplement. It is only
// read. cache belongs to this class alone, which deletes anything stale in it.
// The digests must come from the signed app, not from the input folder.
- (instancetype)initWithInput:(NSString *)input
                        cache:(NSString *)cache
                  audioSHA256:(NSString *)audioSHA256
             supplementSHA256:(NSString *)supplementSHA256 NS_DESIGNATED_INITIALIZER;
- (instancetype)init NS_UNAVAILABLE;

// Names of absent files, or files with a wrong size. Digests are checked later.
@property(nonatomic, readonly) NSArray<NSString *> *missingFiles;

// Runs one route in real time, or only the first 10.24 seconds of the audio to
// try the process. Blocks, so call it on one background queue. Never throws. The
// report counts only if "valid" is true, and "cancelled" tells a stop from a
// failure. progress runs on the same thread, about once a second.
- (NSDictionary<NSString *, id> *)measure:(LabRoute)route
                              onlyTryOut:(BOOL)tryOut
                                progress:(void (^)(NSString *phase, double fraction))progress;

// Any thread. Permanent: later calls to measure stop at once.
- (void)cancel;

@end

NS_ASSUME_NONNULL_END
