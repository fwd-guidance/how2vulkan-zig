const std = @import("std");
const builtin = @import("builtin");
const c = @import("generated/c.zig");
const vk = @import("generated/vk.zig");

const Self = @This();

const vkGetInstanceProcAddr = @extern(vk.PfnGetInstanceProcAddr, .{
    .name = "vkGetInstanceProcAddr",
    .library_name = "vulkan",
});

const InstanceOptions = struct {
    application_name: ?[*:0]const u8 = null,
    application_version: u32 = vk.makeApiVersion(0, 0, 0, 0).toU32(),
    engine_name: ?[*:0]const u8 = null,
    engine_version: u32 = vk.makeApiVersion(0, 0, 0, 0).toU32(),

    enable_validation: bool = builtin.mode == .debug or builtin.mode == .safe,
    extra_extensions: []const [*:0]const u8 = &.{},
    extra_layers: []const [*:0]const u8 = &.{},
};

pub fn init(allocator: std.mem.Allocator, options: InstanceOptions) !vk.InstanceProxy {
    const vkb = vk.BaseWrapper.load(vkGetInstanceProcAddr);

    var appInfo: vk.ApplicationInfo = .{
        .p_application_name = options.application_name,
        .application_version = options.application_version,
        .p_engine_name = options.engine_name,
        .engine_version = options.engine_version,
        .api_version = vk.API_VERSION_1_3.toU32(),
    };

    var layer_names = std.ArrayList([*:0]const u8).empty;
    defer layer_names.deinit(allocator);

    var extension_names = std.ArrayList([*:0]const u8).empty;
    defer extension_names.deinit(allocator);

    if (options.enable_validation) {
        try layer_names.appendSlice(allocator, &[_][*:0]const u8{"VK_LAYER_KHRONOS_validation"});
        try extension_names.append(allocator, vk.extensions.ext_debug_utils.name);
    }

    // the following extensions are to support vulkan in mac os
    // see https://github.com/glfw/glfw/issues/2335
    if (builtin.target.os.tag == .macos) {
        try extension_names.append(allocator, vk.extensions.khr_portability_enumeration.name);
        try extension_names.append(allocator, vk.extensions.khr_get_physical_device_properties_2.name);
    }

    var rgfw_exts_count: usize = 0;
    const rgfw_exts = c.RGFW_getRequiredInstanceExtensions_Vulkan(&rgfw_exts_count);
    try extension_names.appendSlice(allocator, @ptrCast(rgfw_exts[0..rgfw_exts_count]));

    try extension_names.appendSlice(allocator, options.extra_extensions);
    try layer_names.appendSlice(allocator, options.extra_layers);

    const instanceCI = vk.InstanceCreateInfo{
        .p_application_info = &appInfo,
        .enabled_layer_count = @intCast(layer_names.items.len),
        .pp_enabled_layer_names = layer_names.items.ptr,
        .enabled_extension_count = @intCast(extension_names.items.len),
        .pp_enabled_extension_names = extension_names.items.ptr,
        // enumerate_portability_khr to support vulkan in mac os
        // see https://github.com/glfw/glfw/issues/2335
        .flags = if (builtin.target.os.tag == .macos)
            .{ .enumerate_portability_khr = true }
        else
            .{},
    };

    try checkLayersSupported(vkb, allocator, layer_names.items);
    try checkExtensionsSupported(vkb, allocator, extension_names.items);

    const instance = try vkb.createInstance(&instanceCI, null);

    const vki = try allocator.create(vk.InstanceWrapper);
    errdefer allocator.destroy(vki);
    vki.* = vk.InstanceWrapper.load(instance, vkb.dispatch.vkGetInstanceProcAddr.?);

    return vk.InstanceProxy.init(instance, vki);
}

pub fn deinit(instance: vk.InstanceProxy, allocator: std.mem.Allocator) void {
    instance.destroyInstance(null);
    allocator.destroy(instance.wrapper);
}

const InstanceError = error{
    LayerNotPresent,
    ExtensionNotPresent,
};

fn checkLayersSupported(vkb: vk.BaseWrapper, allocator: std.mem.Allocator, requested: []const [*:0]const u8) !void {
    const available = try vkb.enumerateInstanceLayerPropertiesAlloc(allocator);
    defer allocator.free(available);

    outer: for (requested) |req_name| {
        const req = std.mem.span(req_name);
        for (available) |layer| {
            const avail_name = std.mem.sliceTo(&layer.layer_name, 0);
            if (std.mem.eql(u8, req, avail_name)) continue :outer;
        }
        std.log.err("requested Vulkan layer not available: {s}", .{req});
        return InstanceError.LayerNotPresent;
    }
}

fn checkExtensionsSupported(vkb: vk.BaseWrapper, allocator: std.mem.Allocator, requested: []const [*:0]const u8) !void {
    const available = try vkb.enumerateInstanceExtensionPropertiesAlloc(null, allocator);
    defer allocator.free(available);

    outer: for (requested) |req_name| {
        const req = std.mem.span(req_name);
        for (available) |ext| {
            const avail_name = std.mem.sliceTo(&ext.extension_name, 0);
            if (std.mem.eql(u8, req, avail_name)) continue :outer;
        }
        std.log.err("requested Vulkan extension not available: {s}", .{req});
        return InstanceError.ExtensionNotPresent;
    }
}
