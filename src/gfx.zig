const vk = @import("generated/vk.zig");
const c = @import("generated/c.zig");

pub fn toC(handle: anytype) switch (@TypeOf(handle)) {
    vk.Instance => c.VkInstance,
    vk.PhysicalDevice => c.VkPhysicalDevice,
    vk.Device => c.VkDevice,
    vk.SurfaceKHR => c.VkSurfaceKHR,
    vk.Image => c.VkImage,
    vk.Buffer => c.VkBuffer,
    else => @compileError("unsupported handle type: " ++ @typeName(@TypeOf(handle))),
} {
    return @ptrFromInt(@intFromEnum(handle));
}

pub fn fromC(comptime T: type, handle: anytype) T {
    return @enumFromInt(@intFromPtr(handle));
}
