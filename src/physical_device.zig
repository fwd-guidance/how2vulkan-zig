const std = @import("std");
const c = @import("generated/c.zig");
const vk = @import("generated/vk.zig");

pub fn init(allocator: std.mem.Allocator, instance: vk.InstanceProxy) !vk.PhysicalDevice {
    const devices = try instance.enumeratePhysicalDevicesAlloc(allocator);
    defer allocator.free(devices);

    return pickPhysicalDevice(instance, devices).?;
}

pub fn getPhysicalDeviceProperties(instance: vk.InstanceProxy, physicalDevice: vk.PhysicalDevice) vk.PhysicalDeviceProperties2 {
    var props: vk.PhysicalDeviceProperties2 = .{ .properties = std.mem.zeroes(vk.PhysicalDeviceProperties) };
    instance.getPhysicalDeviceProperties2(physicalDevice, &props);
    std.debug.print("device name: {s}\n", .{
        std.mem.sliceTo(&props.properties.device_name, 0),
    });

    return props;
}

fn pickPhysicalDevice(instance: vk.InstanceProxy, devices: []const vk.PhysicalDevice) ?vk.PhysicalDevice {
    var chosen: ?vk.PhysicalDevice = null;
    var bestScore: i32 = -1;

    for (devices) |device| {
        var p_props: vk.PhysicalDeviceProperties2 = .{
            .properties = std.mem.zeroes(vk.PhysicalDeviceProperties),
        };

        instance.getPhysicalDeviceProperties2(device, &p_props);
        const score: i32 = switch (p_props.properties.device_type) {
            .discrete_gpu => 3,
            .integrated_gpu => 2,
            .virtual_gpu => 1,
            .cpu, .other, _ => 0,
        };
        if (score > bestScore) {
            bestScore = score;
            chosen = device;
        }
    }

    return chosen;
}

pub fn getQueueFamily(allocator: std.mem.Allocator, instance: vk.InstanceProxy, physicalDevice: vk.PhysicalDevice) !u32 {
    const queueFamilies = try instance.getPhysicalDeviceQueueFamilyPropertiesAlloc(physicalDevice, allocator);
    defer allocator.free(queueFamilies);

    for (queueFamilies, 0..) |queue, i| {
        if (queue.queue_flags.graphics) {
            return @intCast(i);
        }
    }
    return error.QueueFamilyUnsupported;
}
