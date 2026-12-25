#include "CoreMLSupport.h"
#include "StagedFolder.h"

#include <TargetConditionals.h>

namespace coreml {

std::string text(NSError* error) {
    if (!error) return "unknown error";
    std::string result = error.localizedDescription.UTF8String ?: "";
    if (NSError* cause = error.userInfo[NSUnderlyingErrorKey])
        result += std::string(" / ") + (cause.localizedDescription.UTF8String ?: "");
    return result;
}

NSURL* fileURL(const std::string& path) { return [NSURL fileURLWithPath:@(path.c_str())]; }


MLModelConfiguration* configuration(Units units) {
    auto* result = [MLModelConfiguration new];
    switch (units) {
    case Units::cpuOnly: result.computeUnits = MLComputeUnitsCPUOnly; break;
    case Units::cpuAndNeuralEngine: result.computeUnits = MLComputeUnitsCPUAndNeuralEngine; break;
    case Units::all: result.computeUnits = MLComputeUnitsAll; break;
    case Units::cpuAndGPU: result.computeUnits = MLComputeUnitsCPUAndGPU; break;
    }
    return result;
}

NSDictionary* readManifest(const std::string& folder, int count) {
    NSData* data = [NSData dataWithContentsOfURL:fileURL(folder + "/manifest.json")];
    if (!data) throw std::runtime_error("missing manifest.json in " + folder);
    NSError* error = nil;
    id value = [NSJSONSerialization JSONObjectWithData:data options:0 error:&error];
    if (![value isKindOfClass:NSDictionary.class]) throw std::runtime_error("unreadable manifest: " + text(error));
    NSDictionary* manifest = value;
    if (![manifest[@"schema"] isEqual:@1] || ![manifest[@"segments"] isEqual:@(count)])
        throw std::runtime_error("unsupported manifest");
    for (NSString* field in @[ @"settings", @"sources" ]) {
        NSDictionary* values = manifest[field];
        if (![values isKindOfClass:NSDictionary.class] || !values.count)
            throw std::runtime_error(std::string("the manifest has no valid ") + field.UTF8String);
        for (NSString* key in values) {
            if (![values[key] isKindOfClass:NSString.class])
                throw std::runtime_error(std::string("the manifest has a value that is not text: ") + field.UTF8String + "." + (key.UTF8String ?: "?"));
        }
    }
    return manifest;
}

void checkSources(NSDictionary* manifest, const std::vector<std::string>& sources) {
    NSDictionary* expected = manifest[@"sources"];
    for (const auto& source : sources) {
        const auto split = source.find(':');
        NSString* digest = expected[@(source.substr(0, split).c_str())];
        if (![digest isEqual:@(source.substr(split + 1).c_str())])
            throw std::runtime_error("the Core ML models were exported from different data: " + source.substr(0, split));
    }
}

std::string settingsText(NSDictionary* manifest) {
    NSData* settings = [NSJSONSerialization dataWithJSONObject:manifest[@"settings"] options:NSJSONWritingSortedKeys error:nil];
    if (!settings) throw std::runtime_error("cannot read the manifest settings");
    return {static_cast<const char*>(settings.bytes), settings.length};
}

MLModel* loadModel(const std::string& folder, const std::string& name, Units units) {
    NSError* error = nil;
    MLModel* model = [MLModel modelWithContentsOfURL:fileURL(folder + "/" + name + ".mlmodelc") configuration:configuration(units) error:&error];
    if (!model) throw std::runtime_error("cannot load " + name + ": " + text(error));
    return model;
}

std::vector<double> compileModels(const std::string& packages, const std::string& output,
                                  const std::vector<std::string>& names, const Step& step) {
    @autoreleasepool {
#if TARGET_OS_IPHONE
        if (NSThread.isMainThread) throw std::runtime_error("compile packages on a background thread");
#endif
        StagedFolder folder(output);
        NSFileManager* files = NSFileManager.defaultManager;
        std::vector<double> times;
        for (const auto& name : names) {
            if (step) step("compile", double(times.size()) / double(names.size()));
            @autoreleasepool {
                __block NSURL* compiled = nil;
                __block NSError* failure = nil;
                const auto done = dispatch_semaphore_create(0);
                const auto start = Clock::now();
                [MLModel compileModelAtURL:fileURL(packages + "/" + name + ".mlpackage")
                         completionHandler:^(NSURL* url, NSError* reason) {
                             compiled = url;
                             failure = reason;
                             dispatch_semaphore_signal(done);
                         }];
                dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
                if (!compiled) throw std::runtime_error("cannot compile " + name + ": " + text(failure));
                times.push_back(since(start));
                NSError* error = nil;
                if (![files moveItemAtURL:compiled toURL:fileURL(folder.path() + "/" + name + ".mlmodelc") error:&error]) {
                    [files removeItemAtURL:compiled error:nil];
                    throw std::runtime_error("cannot store " + name + ": " + text(error));
                }
            }
        }
        NSError* error = nil;
        if (![files copyItemAtURL:fileURL(packages + "/manifest.json") toURL:fileURL(folder.path() + "/manifest.json") error:&error])
            throw std::runtime_error("cannot copy the manifest: " + text(error));
        folder.commit();
        return times;
    }
}

namespace {

NSString* deviceName(id<MLComputeDeviceProtocol> device) {
    if ([device isKindOfClass:MLNeuralEngineComputeDevice.class]) return @"ANE";
    if ([device isKindOfClass:MLGPUComputeDevice.class]) return @"GPU";
    return [device isKindOfClass:MLCPUComputeDevice.class] ? @"CPU" : @"unknown";
}

void add(NSMutableDictionary* counts, NSString* key, double amount) {
    counts[key] = @([counts[key] doubleValue] + amount);
}

} // namespace

std::string planModels(const std::string& folder, const std::vector<std::string>& names, Units units) {
    @autoreleasepool {
        NSMutableArray* models = [NSMutableArray new];
        NSMutableDictionary *preferred = [NSMutableDictionary new], *cost = [NSMutableDictionary new];
        NSMutableDictionary* unplaced = [NSMutableDictionary new];
        for (size_t i = 0; i < names.size(); ++i) {
            const auto& name = names[i];
            __block MLComputePlan* plan = nil;
            __block NSError* failure = nil;
            const auto done = dispatch_semaphore_create(0);
            [MLComputePlan loadContentsOfURL:fileURL(folder + "/" + name + ".mlmodelc")
                               configuration:configuration(units)
                           completionHandler:^(MLComputePlan* result, NSError* reason) {
                               plan = result;
                               failure = reason;
                               dispatch_semaphore_signal(done);
                           }];
            dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
            if (!plan) throw std::runtime_error("no compute plan for " + name + ": " + text(failure));
            MLModelStructureProgramFunction* function = plan.modelStructure.program.functions[@"main"];
            if (!function) throw std::runtime_error("no main function in " + name);
            NSMutableArray* operations = [NSMutableArray new];
            for (MLModelStructureProgramOperation* operation in function.block.operations) {
                MLComputePlanDeviceUsage* usage = [plan computeDeviceUsageForMLProgramOperation:operation];
                if (!usage) { // Constants have no device. Others are worth a look.
                    if (![operation.operatorName hasSuffix:@"const"]) add(unplaced, operation.operatorName, 1);
                    continue;
                }
                const double weight = [plan estimatedCostOfMLProgramOperation:operation].weight;
                NSString* device = deviceName(usage.preferredComputeDevice);
                NSMutableArray* supported = [NSMutableArray new];
                for (id<MLComputeDeviceProtocol> item in usage.supportedComputeDevices) [supported addObject:deviceName(item)];
                add(preferred, device, 1);
                add(cost, device, weight / double(names.size()));
                [operations addObject:@{
                    @"operator" : operation.operatorName,
                    @"output" : operation.outputs.firstObject.name ?: @"",
                    @"preferred" : device,
                    @"supported" : supported,
                    @"cost" : @(weight)
                }];
            }
            [models addObject:@{@"segment" : @(i), @"operations" : operations}];
        }
        NSDictionary* report = @{
            @"kind" : @"MLComputePlan prediction, not a measurement",
            @"preferredOperations" : preferred,
            @"meanEstimatedCostByPreferredDevice" : cost,
            @"operationsWithoutDevice" : unplaced,
            @"models" : models
        };
        NSError* error = nil;
        NSData* data = [NSJSONSerialization dataWithJSONObject:report
                                                       options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys error:&error];
        if (!data) throw std::runtime_error("cannot write the plan: " + text(error));
        return {static_cast<const char*>(data.bytes), data.length};
    }
}

} // namespace coreml
