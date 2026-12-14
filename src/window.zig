const std = @import("std");
const c = @import("generated/c.zig");
const vk = @import("generated/vk.zig");

pub fn init(width: i32, height: i32) !*c.RGFW_window {
    const initRes = c.RGFW_init("how2vulkan", c.RGFW_initVulkan); // className, flags
    if (initRes < 0) return error.RGFWInitFailed;

    const window = c.RGFW_createWindow("Vulkan", 0, 0, width, height, c.RGFW_windowRawMouse);
    if (window == null) return error.WindowCreationFailed;

    return window.?;
}

pub fn deinit(window: ?*c.RGFW_window) void {
    c.RGFW_window_close(window);
}
