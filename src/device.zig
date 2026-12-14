const std = @import("std");
const c = @import("generated/c.zig");
const vk = @import("generated/vk.zig");
const gfx = @import("gfx.zig");

const required_device_extensions = [_][*:0]const u8{vk.extensions.khr_swapchain.name};

pub fn init(allocator: std.mem.Allocator, instance: vk.InstanceProxy, physicalDevice: vk.PhysicalDevice, queueFamily: u32) !vk.DeviceProxy {
    const res = c.RGFW_getPhysicalDevicePresentationSupport_Vulkan(gfx.toC(instance.handle), gfx.toC(physicalDevice), queueFamily);
    if (res != c.RGFW_TRUE) return error.NoPresentationSupport;

    const qfpriorties = [_]f32{1.0};
    const queueCI: vk.DeviceQueueCreateInfo = .{
        .queue_family_index = queueFamily,
        .queue_count = 1,
        .p_queue_priorities = &qfpriorties,
    };

    const queueCIs = [_]vk.DeviceQueueCreateInfo{queueCI};

    var enabledVk12Features: vk.PhysicalDeviceVulkan12Features = .{
        .descriptor_indexing = .true,
        .shader_sampled_image_array_non_uniform_indexing = .true,
        .descriptor_binding_variable_descriptor_count = .true,
        .runtime_descriptor_array = .true,
        .buffer_device_address = .true,
    };

    const enabledVk13Features: vk.PhysicalDeviceVulkan13Features = .{
        .p_next = &enabledVk12Features,
        .synchronization_2 = .true,
        .dynamic_rendering = .true,
    };

    const enabledVk10Features: vk.PhysicalDeviceFeatures = .{ .sampler_anisotropy = .true, .shader_int_64 = .true };

    const deviceCI: vk.DeviceCreateInfo = .{
        .p_next = &enabledVk13Features,
        .queue_create_info_count = queueCIs.len,
        .p_queue_create_infos = &queueCIs,
        .enabled_extension_count = required_device_extensions.len,
        .pp_enabled_extension_names = &required_device_extensions,
        .p_enabled_features = &enabledVk10Features,
    };

    const device = try instance.createDevice(physicalDevice, &deviceCI, null);

    const vkd = try allocator.create(vk.DeviceWrapper);
    errdefer allocator.destroy(vkd);
    vkd.* = vk.DeviceWrapper.load(device, instance.wrapper.dispatch.vkGetDeviceProcAddr.?);

    return vk.DeviceProxy.init(device, vkd);
}

pub fn deinit(device: vk.DeviceProxy, allocator: std.mem.Allocator) void {
    device.destroyDevice(null);
    allocator.destroy(device.wrapper);
}
