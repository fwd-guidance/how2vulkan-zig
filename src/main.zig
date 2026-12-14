const std = @import("std");
const builtin = @import("builtin");
const c = @import("generated/c.zig");
const shaders = @import("shaders");
const vk = @import("generated/vk.zig");

const gfx = @import("gfx.zig");

const Window = @import("window.zig");
const Instance = @import("instance.zig");
const PhysicalDevice = @import("physical_device.zig");
const Device = @import("device.zig");

// NOTE: from https://github.com/Snektron/vulkan-zig/blob/master/examples/graphics_context.zig
/// There are 3 levels of bindings in vulkan-zig:
/// - The Dispatch types (vk.BaseDispatch, vk.InstanceDispatch, vk.DeviceDispatch)
///   are "plain" structs which just contain the function pointers for a particular
///   object.
/// - The Wrapper types (vk.Basewrapper, vk.InstanceWrapper, vk.DeviceWrapper) contains
///   the Dispatch type, as well as Ziggified Vulkan functions - these return Zig errors,
///   etc.
/// - The Proxy types (vk.InstanceProxy, vk.DeviceProxy, vk.CommandBufferProxy,
///   vk.QueueProxy) contain a pointer to a Wrapper and also contain the object's handle.
///   Calling Ziggified functions on these types automatically passes the handle as
///   the first parameter of each function. Note that this type accepts a pointer to
///   a wrapper struct as there is a problem with LLVM where embedding function pointers
///   and object pointer in the same struct leads to missed optimizations. If the wrapper
///   member is a pointer, LLVM will try to optimize it as any other vtable.
const required_layer_names = [_][*:0]const u8{"VK_LAYER_KHRONOS_validation"};
const required_device_extensions = [_][*:0]const u8{vk.extensions.khr_swapchain.name};

const enableValidationLayers = switch (builtin.mode) {
    .Debug, .ReleaseSafe => true,
    else => false,
};

const mat4 = [4][4]f32;
const Quat = struct { x: f32, y: f32, z: f32, w: f32 };

fn identity() mat4 {
    return .{
        .{ 1, 0, 0, 0 },
        .{ 0, 1, 0, 0 },
        .{ 0, 0, 1, 0 },
        .{ 0, 0, 0, 1 },
    };
}

fn mat4Mul(a: mat4, b: mat4) mat4 {
    var result: mat4 = undefined;
    var col: usize = 0;
    while (col < 4) : (col += 1) {
        var row: usize = 0;
        while (row < 4) : (row += 1) {
            var sum: f32 = 0;
            var k: usize = 0;
            while (k < 4) : (k += 1) sum += a[k][row] * b[col][k];
            result[col][row] = sum;
        }
    }
    return result;
}

// Equivalent to glm::translate(glm::mat4(1.0f), v) — since the original
// always starts from identity, this skips the general "m * translation" form.
fn translate(v: [3]f32) mat4 {
    return .{
        .{ 1, 0, 0, 0 },
        .{ 0, 1, 0, 0 },
        .{ 0, 0, 1, 0 },
        .{ v[0], v[1], v[2], 1 },
    };
}

// glm::perspectiveRH_ZO — right-handed, [0,1] depth range (matches your
// GLM_FORCE_DEPTH_ZERO_TO_ONE define).
fn perspective(fovy: f32, aspect: f32, near: f32, far: f32) mat4 {
    const tan_half_fovy = @tan(fovy / 2.0);
    var result: mat4 = std.mem.zeroes(mat4);
    result[0][0] = 1.0 / (aspect * tan_half_fovy);
    result[1][1] = 1.0 / tan_half_fovy;
    result[2][2] = far / (near - far);
    result[2][3] = -1.0;
    result[3][2] = -(far * near) / (far - near);
    return result;
}

// glm::quat(vec3 eulerAngle) — pitch=x, yaw=y, roll=z, applied in that order.
fn quatFromEuler(euler: [3]f32) Quat {
    const cx = @cos(euler[0] * 0.5);
    const cy = @cos(euler[1] * 0.5);
    const cz = @cos(euler[2] * 0.5);
    const sx = @sin(euler[0] * 0.5);
    const sy = @sin(euler[1] * 0.5);
    const sz = @sin(euler[2] * 0.5);

    return .{
        .w = cx * cy * cz + sx * sy * sz,
        .x = sx * cy * cz - cx * sy * sz,
        .y = cx * sy * cz + sx * cy * sz,
        .z = cx * cy * sz - sx * sy * cz,
    };
}

// glm::mat4_cast(quat)
fn mat4FromQuat(q: Quat) mat4 {
    const qxx = q.x * q.x;
    const qyy = q.y * q.y;
    const qzz = q.z * q.z;
    const qxz = q.x * q.z;
    const qxy = q.x * q.y;
    const qyz = q.y * q.z;
    const qwx = q.w * q.x;
    const qwy = q.w * q.y;
    const qwz = q.w * q.z;

    return .{
        .{ 1 - 2 * (qyy + qzz), 2 * (qxy + qwz), 2 * (qxz - qwy), 0 },
        .{ 2 * (qxy - qwz), 1 - 2 * (qxx + qzz), 2 * (qyz + qwx), 0 },
        .{ 2 * (qxz + qwy), 2 * (qyz - qwx), 1 - 2 * (qxx + qyy), 0 },
        .{ 0, 0, 0, 1 },
    };
}

const maxFramesInFlight: u32 = 2;

pub const Vertex = extern struct {
    pos: [3]f32,
    normal: [3]f32,
    uv: [2]f32,
};

pub const ShaderData = extern struct {
    projection: mat4 = undefined,
    view: mat4 = undefined,
    model: [3]mat4 = undefined,
    lightPos: [4]f32 = .{ 0.0, -10.0, 10.0, 0.0 },
    selected: u32 = 1,
};

pub const ShaderDataBuffer = struct {
    allocation: c.VmaAllocation = undefined,
    allocationInfo: c.VmaAllocationInfo = undefined,
    buffer: vk.Buffer = .null_handle,
    deviceAddress: vk.DeviceAddress = undefined,
};

pub const Texture = struct {
    allocation: c.VmaAllocation = undefined,
    image: vk.Image = .null_handle,
    view: vk.ImageView = .null_handle,
    sampler: vk.Sampler = .null_handle,
};

const vkGetInstanceProcAddr = @extern(vk.PfnGetInstanceProcAddr, .{
    .name = "vkGetInstanceProcAddr",
    .library_name = "vulkan",
});

const ReadCtx = struct {
    io: std.Io,
    allocator: std.mem.Allocator,
};

fn readFileCallback(
    ctx: ?*anyopaque,
    filename: [*c]const u8,
    is_mtl: c_int,
    obj_filename: [*c]const u8,
    buf: [*c][*c]u8,
    len: [*c]usize,
) callconv(.c) void {
    _ = is_mtl;
    _ = obj_filename;

    const read_ctx: *ReadCtx = @ptrCast(@alignCast(ctx.?));
    const path = std.mem.span(filename);

    const data = std.Io.Dir.cwd().readFileAlloc(
        read_ctx.io,
        path,
        read_ctx.allocator,
        .unlimited
    ) catch {
        buf.* = null;
        len.* = 0;
        return;
    };

    buf.* = data.ptr;
    len.* = data.len;
}

const Vulkan = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    window: ?*c.RGFW_window,
    windowResized: bool = false,
    instance: vk.InstanceProxy,

    imageFormat: vk.Format, // NOTE: technically this is not gauranteed to be supported. we should query getPhysicalDeviceSurfaceFormatsKHR, but this seems fine for now

    vmaAllocator: c.VmaAllocator,
    physicalDevice: vk.PhysicalDevice,
    physicalDeviceProperties: vk.PhysicalDeviceProperties2,
    device: vk.DeviceProxy,
    graphicsQueue: vk.Queue,
    surface: vk.SurfaceKHR,
    surfaceCapabilities: vk.SurfaceCapabilitiesKHR,

    swapchain: vk.SwapchainKHR,
    swapchainImages: []vk.Image,
    swapchainImageViews: []vk.ImageView,

    depthFormat: vk.Format,
    depthImage: vk.Image,
    depthImageAllocation: c.VmaAllocation,
    depthImageView: vk.ImageView,

    vBuffer: vk.Buffer,
    vBufferAllocation: c.VmaAllocation,

    shaderDataBuffers: [maxFramesInFlight]ShaderDataBuffer,
    commandBuffers: [maxFramesInFlight]vk.CommandBuffer,
    commandPool: vk.CommandPool,
    fences: [maxFramesInFlight]vk.Fence,
    imageAcquiredSemaphores: [maxFramesInFlight]vk.Semaphore,
    renderCompleteSemaphores: []vk.Semaphore,

    textures: [3]Texture,
    descriptorPool: vk.DescriptorPool,
    descriptorSetLayoutTex: vk.DescriptorSetLayout,
    descriptorSetTex: vk.DescriptorSet,

    vertexModule: vk.ShaderModule,
    fragmentModule: vk.ShaderModule,

    pipelineLayout: vk.PipelineLayout,
    pipeline: vk.Pipeline,

    updateSwapchain: bool,
    imageIndex: u32,

    shaderData: ShaderData = .{},
    camPos: [3]f32 = .{ 0.0, 0.0, -6.0 },
    objectRotations: [3][3]f32 = .{
        .{ 0.0, 0.0, 0.0 },
        .{ 0.0, 0.0, 0.0 },
        .{ 0.0, 0.0, 0.0 },
    },
    vBufferSize: vk.DeviceSize = 0,
    indexCount: u32 = 0,

    pub fn init(self: *Vulkan) !void {
        self.shaderData = .{};
        self.camPos = .{ 0.0, 0.0, -6.0 };
        self.objectRotations = .{
            .{ 0.0, 0.0, 0.0 },
            .{ 0.0, 0.0, 0.0 },
            .{ 0.0, 0.0, 0.0 },
        };
        self.windowResized = false;
        self.indexCount = 0;
        self.vBufferSize = 0;

        self.window = try Window.init(1200, 800);
        c.RGFW_window_setUserPtr(self.window, self);

        self.instance = try Instance.init(self.allocator, .{});
        self.physicalDevice = try PhysicalDevice.init(self.allocator, self.instance);
        self.physicalDeviceProperties = PhysicalDevice.getPhysicalDeviceProperties(self.instance, self.physicalDevice);

        const queueFamily = try PhysicalDevice.getQueueFamily(self.allocator, self.instance, self.physicalDevice);
        self.device = try Device.init(self.allocator, self.instance, self.physicalDevice, queueFamily);
        self.graphicsQueue = self.device.getDeviceQueue(queueFamily, 0);

        self.vmaAllocator = try initVma(self.instance, self.physicalDevice, self.device);
        self.surface = try initSurface(self.window, self.instance);

        self.surfaceCapabilities = try self.instance.getPhysicalDeviceSurfaceCapabilitiesKHR(self.physicalDevice, self.surface);
        try self.initSwapchain();
        try self.loadMeshes();
        try self.initShaderDataBuffers();
        try self.initSyncObjects();
        try self.initCommandBuffers();

        try self.loadTextures();

        self.vertexModule = try initShaderModule(self.device, &shaders.vert);
        self.fragmentModule = try initShaderModule(self.device, &shaders.frag);

        try self.initPipeline();
    }

    pub fn deinit(self: *Vulkan) void {
        self.device.deviceWaitIdle() catch {};
        Window.deinit(self.window);

        self.device.destroyPipeline(self.pipeline, null);
        self.device.destroyPipelineLayout(self.pipelineLayout, null);

        self.device.destroyShaderModule(self.vertexModule, null);
        self.device.destroyShaderModule(self.fragmentModule, null);
        self.device.destroyDescriptorSetLayout(self.descriptorSetLayoutTex, null);
        self.device.destroyDescriptorPool(self.descriptorPool, null);

        self.device.destroyCommandPool(self.commandPool, null);

        for (self.renderCompleteSemaphores) |semaphore| {
            self.device.destroySemaphore(semaphore, null);
        }
        self.allocator.free(self.renderCompleteSemaphores);

        for (0..maxFramesInFlight) |i| {
            self.device.destroySemaphore(self.imageAcquiredSemaphores[i], null);
            self.device.destroyFence(self.fences[i], null);
        }

        for (self.swapchainImageViews) |view| {
            self.device.destroyImageView(view, null);
        }

        self.allocator.free(self.swapchainImages);
        self.allocator.free(self.swapchainImageViews);

        self.device.destroyImageView(self.depthImageView, null);
        for (0..self.textures.len) |i| {
            self.device.destroySampler(self.textures[i].sampler, null);
            c.vmaDestroyImage(self.vmaAllocator, gfx.toC(self.textures[i].image), self.textures[i].allocation);
            self.device.destroyImageView(self.textures[i].view, null);
        }
        for (0..maxFramesInFlight) |i| {
            c.vmaDestroyBuffer(self.vmaAllocator, gfx.toC(self.shaderDataBuffers[i].buffer), self.shaderDataBuffers[i].allocation);
        }
        c.vmaDestroyBuffer(self.vmaAllocator, gfx.toC(self.vBuffer), self.vBufferAllocation);
        c.vmaDestroyImage(self.vmaAllocator, gfx.toC(self.depthImage), self.depthImageAllocation);
        c.vmaDestroyAllocator(self.vmaAllocator);
        self.device.destroySwapchainKHR(self.swapchain, null);
        self.instance.destroySurfaceKHR(self.surface, null);

        Device.deinit(self.device, self.allocator);
        Instance.deinit(self.instance, self.allocator);
    }

    pub fn initVma(instance: vk.InstanceProxy, physicalDevice: vk.PhysicalDevice, device: vk.DeviceProxy) !c.VmaAllocator {
        var vkFunctions: c.VmaVulkanFunctions = .{
            .vkGetInstanceProcAddr = @ptrCast(vkGetInstanceProcAddr),
            .vkGetDeviceProcAddr = @ptrCast(instance.wrapper.dispatch.vkGetDeviceProcAddr.?),
        };

        const allocatorCI: c.VmaAllocatorCreateInfo = .{
            .flags = c.VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT,
            .physicalDevice = gfx.toC(physicalDevice),
            .device = gfx.toC(device.handle),
            .pVulkanFunctions = &vkFunctions,
            .instance = gfx.toC(instance.handle),
            .vulkanApiVersion = c.VK_API_VERSION_1_4,
        };

        var allocator: c.VmaAllocator = undefined;
        if (c.vmaCreateAllocator(&allocatorCI, &allocator) != c.VK_SUCCESS) {
            return error.VmaAllocatorCreationFailed;
        }
        return allocator;
    }

    pub fn initSurface(window: ?*c.RGFW_window, instance: vk.InstanceProxy) !vk.SurfaceKHR {
        var surface: c.VkSurfaceKHR = null;
        const res = c.RGFW_window_createSurface_Vulkan(window, gfx.toC(instance.handle), &surface);
        if (res != c.VK_SUCCESS) return error.SurfaceCreationFailed;

        return gfx.fromC(vk.SurfaceKHR, surface);
    }

    pub fn initSwapchain(self: *Vulkan) !void {
        var swapchainExtent: vk.Extent2D = .{
            .width = self.surfaceCapabilities.current_extent.width,
            .height = self.surfaceCapabilities.current_extent.height,
        };

        var height: i32 = 0;
        var width: i32 = 0;
        _ = c.RGFW_window_getSize(self.window, &width, &height);

        // on wayland, the surface size is actually determined by the window size
        if (self.surfaceCapabilities.current_extent.width == 0xFFFFFFFF) {
            swapchainExtent = .{
                .width = @intCast(width),
                .height = @intCast(height),
            };
        }

        self.imageFormat = .b8g8r8a8_srgb; // NOTE: technically this is not gauranteed to be supported. we should query getPhysicalDeviceSurfaceFormatsKHR, but this seems fine for now
        var swapchainCI: vk.SwapchainCreateInfoKHR = .{
            .surface = self.surface,
            .min_image_count = self.surfaceCapabilities.min_image_count + 1,
            .image_format = self.imageFormat,
            .image_color_space = .srgb_nonlinear_khr,
            .image_extent = swapchainExtent,
            .image_array_layers = 1,
            .image_usage = .{ .color_attachment = true },
            .pre_transform = .{ .identity_khr = true },
            .composite_alpha = .{ .opaque_khr = true },
            .present_mode = .fifo_khr,
            .image_sharing_mode = .exclusive, // NOTE: since theres only one queue family for graphics and presentation, exclusive is ideal
            .clipped = .true,
        };

        self.swapchain = try self.device.createSwapchainKHR(&swapchainCI, null);

        self.swapchainImages = try self.device.getSwapchainImagesAllocKHR(self.swapchain, self.allocator);

        self.swapchainImageViews = try self.allocator.alloc(vk.ImageView, self.swapchainImages.len);
        errdefer self.allocator.free(self.swapchainImageViews);

        for (self.swapchainImages, 0..) |image, i| {
            var viewCI: vk.ImageViewCreateInfo = .{
                .components = .{ .r = .identity, .g = .identity, .b = .identity, .a = .identity },
                .image = image,
                .view_type = .@"2d",
                .format = self.imageFormat,
                .subresource_range = .{
                    .aspect_mask = .{ .color = true },
                    .base_array_layer = 0,
                    .base_mip_level = 0,
                    .level_count = 1,
                    .layer_count = 1,
                },
            };
            self.swapchainImageViews[i] = try self.device.createImageView(&viewCI, null);
        }

        const depthFormatList: [2]vk.Format = .{ .d32_sfloat_s8_uint, .d24_unorm_s8_uint };
        var depthFormat: vk.Format = .undefined;
        for (depthFormatList) |format| {
            var formatProperties: vk.FormatProperties2 = .{ .format_properties = undefined };
            self.instance.getPhysicalDeviceFormatProperties2(self.physicalDevice, format, &formatProperties);
            if (formatProperties.format_properties.optimal_tiling_features.depth_stencil_attachment) {
                depthFormat = format;
                break;
            }
        }

        const depthImageCI: vk.ImageCreateInfo = .{
            .image_type = .@"2d",
            .format = depthFormat,
            .extent = .{ .width = @intCast(width), .height = @intCast(height), .depth = 1 },
            .mip_levels = 1,
            .array_layers = 1,
            .samples = .{ .@"1" = true },
            .tiling = .optimal,
            .usage = .{ .depth_stencil_attachment = true },
            .initial_layout = .undefined,
            .sharing_mode = .exclusive,
        };

        const allocCI: c.VmaAllocationCreateInfo = .{
            .flags = c.VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT,
            .usage = c.VMA_MEMORY_USAGE_AUTO,
        };

        _ = c.vmaCreateImage(self.vmaAllocator, @ptrCast(&depthImageCI), &allocCI, @ptrCast(&self.depthImage), &self.depthImageAllocation, null);

        const depthViewCI: vk.ImageViewCreateInfo = .{
            .image = self.depthImage,
            .view_type = .@"2d",
            .format = depthFormat,
            .components = .{
                .r = .identity,
                .g = .identity,
                .b = .identity,
                .a = .identity,
            },
            .subresource_range = .{
                .aspect_mask = .{ .depth = true },
                .level_count = 1,
                .layer_count = 1,
                .base_mip_level = 0,
                .base_array_layer = 0,
            },
        };

        self.depthImageView = try self.device.createImageView(&depthViewCI, null);
        self.depthFormat = depthFormat;
    }

    pub fn loadMeshes(self: *Vulkan) !void {
        var attrib: c.tinyobj_attrib_t = undefined;
        c.tinyobj_attrib_init(&attrib);

        var shapes: [*c]c.tinyobj_shape_t = null;
        var num_shapes: usize = 0;
        var materials: [*c]c.tinyobj_material_t = null;
        var num_materials: usize = 0;

        var read_ctx = ReadCtx{ .io = self.io, .allocator = std.heap.c_allocator };

        const ret = c.tinyobj_parse_obj(
            &attrib,
            &shapes,
            &num_shapes,
            &materials,
            &num_materials,
            "assets/suzanne.obj",
            readFileCallback,
            &read_ctx,
            c.TINYOBJ_FLAG_TRIANGULATE,
        );
        std.debug.assert(ret == c.TINYOBJ_SUCCESS);

        var vertices: std.ArrayList(Vertex) = .empty;
        defer vertices.deinit(self.allocator);
        var indices: std.ArrayList(u16) = .empty;
        defer indices.deinit(self.allocator);

        std.debug.assert(attrib.num_faces == attrib.num_face_num_verts * 3);
        const index_total: usize = attrib.num_faces;
        var i: usize = 0;

        while (i < index_total) : (i += 1) {
            const idx = attrib.faces[i];

            const vi: usize = @intCast(idx.v_idx);
            const ni: usize = @intCast(idx.vn_idx);
            const ti: usize = @intCast(idx.vt_idx);

            const v = Vertex{
                .pos = .{
                    attrib.vertices[vi * 3 + 0],
                    -attrib.vertices[vi * 3 + 1],
                    attrib.vertices[vi * 3 + 2],
                },
                .normal = .{
                    attrib.normals[ni * 3 + 0],
                    -attrib.normals[ni * 3 + 1],
                    attrib.normals[ni * 3 + 2],
                },
                .uv = .{
                    attrib.texcoords[ti * 2 + 0],
                    1.0 - attrib.texcoords[ti * 2 + 1],
                },
            };

            try vertices.append(self.allocator, v);
            try indices.append(self.allocator, @intCast(indices.items.len));
        }

        defer c.tinyobj_attrib_free(&attrib);
        defer c.tinyobj_shapes_free(shapes, num_shapes);
        defer c.tinyobj_materials_free(materials, num_materials);

        const v_buf_size: vk.DeviceSize = @sizeOf(Vertex) * vertices.items.len;
        const i_buf_size: vk.DeviceSize = @sizeOf(u16) * indices.items.len;

        self.indexCount = @intCast(indices.items.len);
        self.vBufferSize = v_buf_size;

        const bufferCI: vk.BufferCreateInfo = .{
            .size = v_buf_size + i_buf_size,
            .usage = .{ .vertex_buffer = true, .index_buffer = true },
            .sharing_mode = .exclusive,
        };

        const vBufferAllocCI: c.VmaAllocationCreateInfo = .{
            .flags = c.VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                c.VMA_ALLOCATION_CREATE_HOST_ACCESS_ALLOW_TRANSFER_INSTEAD_BIT |
                c.VMA_ALLOCATION_CREATE_MAPPED_BIT,
            .usage = c.VMA_MEMORY_USAGE_AUTO,
        };
        var vBufferAllocInfo: c.VmaAllocationInfo = undefined;

        var vBufferC: c.VkBuffer = undefined;
        _ = c.vmaCreateBuffer(
            self.vmaAllocator,
            @ptrCast(&bufferCI),
            &vBufferAllocCI,
            &vBufferC,
            &self.vBufferAllocation,
            &vBufferAllocInfo,
        );

        self.vBuffer = gfx.fromC(vk.Buffer, vBufferC);

        const mapped: [*]u8 = @ptrCast(vBufferAllocInfo.pMappedData.?);
        @memcpy(mapped[0..v_buf_size], std.mem.sliceAsBytes(vertices.items));
        @memcpy(mapped[v_buf_size..][0..i_buf_size], std.mem.sliceAsBytes(indices.items));
    }

    pub fn initShaderDataBuffers(self: *Vulkan) !void {
        for (0..maxFramesInFlight) |i| {
            const uBufferCI: vk.BufferCreateInfo = .{
                .size = @sizeOf(ShaderData),
                .usage = .{ .shader_device_address = true },
                .sharing_mode = .exclusive,
            };

            const uBufferAllocCI: c.VmaAllocationCreateInfo = .{
                .flags = c.VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | c.VMA_ALLOCATION_CREATE_HOST_ACCESS_ALLOW_TRANSFER_INSTEAD_BIT | c.VMA_ALLOCATION_CREATE_MAPPED_BIT,
                .usage = c.VMA_MEMORY_USAGE_AUTO,
            };

            var shaderDataBufferC: c.VkBuffer = undefined;
            _ = c.vmaCreateBuffer(self.vmaAllocator, @ptrCast(&uBufferCI), &uBufferAllocCI, &shaderDataBufferC, &self.shaderDataBuffers[i].allocation, &self.shaderDataBuffers[i].allocationInfo);
            self.shaderDataBuffers[i].buffer = gfx.fromC(vk.Buffer, shaderDataBufferC);

            const uBufferBdaInfo: vk.BufferDeviceAddressInfo = .{
                .buffer = self.shaderDataBuffers[i].buffer,
            };

            self.shaderDataBuffers[i].deviceAddress = self.device.getBufferDeviceAddress(&uBufferBdaInfo);
        }
    }

    pub fn initSyncObjects(self: *Vulkan) !void {
        const semaphoreCI: vk.SemaphoreCreateInfo = .{};
        const fenceCI: vk.FenceCreateInfo = .{
            .flags = .{ .signaled = true },
        };

        for (0..maxFramesInFlight) |i| {
            self.fences[i] = try self.device.createFence(&fenceCI, null);
            self.imageAcquiredSemaphores[i] = try self.device.createSemaphore(&semaphoreCI, null);
        }

        var renderCompleteSemaphores: std.ArrayList(vk.Semaphore) = try .initCapacity(self.allocator, self.swapchainImages.len);
        defer renderCompleteSemaphores.deinit(self.allocator);

        for (0..self.swapchainImages.len) |_| {
            const sema = try self.device.createSemaphore(&semaphoreCI, null);
            renderCompleteSemaphores.appendAssumeCapacity(sema);
        }

        self.renderCompleteSemaphores = try renderCompleteSemaphores.toOwnedSlice(self.allocator);
    }

    pub fn initCommandBuffers(self: *Vulkan) !void {
        const commandPoolCI: vk.CommandPoolCreateInfo = .{
            .flags = .{ .reset_command_buffer = true },
            .queue_family_index = try PhysicalDevice.getQueueFamily(self.allocator, self.instance, self.physicalDevice),
        };

        self.commandPool = try self.device.createCommandPool(&commandPoolCI, null);

        const cbAllocCI: vk.CommandBufferAllocateInfo = .{
            .command_pool = self.commandPool,
            .command_buffer_count = maxFramesInFlight,
            .level = .primary, // NOTE: this seems like a fine default for this example
        };

        try self.device.allocateCommandBuffers(&cbAllocCI, &self.commandBuffers);
    }

    pub fn loadTextures(self: *Vulkan) !void {
        var textureDescriptors: std.ArrayList(vk.DescriptorImageInfo) = .empty;
        defer textureDescriptors.deinit(self.allocator);

        for (0..self.textures.len) |i| {
            var ktxTexture: [*c]c.ktxTexture = null;
            const filename = try self.allocator.printSentinel("assets/suzanne{d}.ktx", .{i}, 0);
            defer self.allocator.free(filename);

            _ = c.ktxTexture_CreateFromNamedFile(filename, c.KTX_TEXTURE_CREATE_LOAD_IMAGE_DATA_BIT, &ktxTexture);

            const texImgCI: vk.ImageCreateInfo = .{
                .image_type = .@"2d",
                .format = @enumFromInt(c.ktxTexture_GetVkFormat(ktxTexture)),
                .extent = .{
                    .width = ktxTexture.*.baseWidth,
                    .height = ktxTexture.*.baseHeight,
                    .depth = 1,
                },
                .mip_levels = ktxTexture.*.numLevels,
                .array_layers = 1,
                .samples = .{ .@"1" = true },
                .tiling = .optimal,
                .usage = .{ .transfer_dst = true, .sampled = true },
                .initial_layout = .undefined,
                .sharing_mode = .exclusive,
            };

            const texImgAllocCI: c.VmaAllocationCreateInfo = .{
                .usage = c.VMA_MEMORY_USAGE_AUTO,
            };

            _ = c.vmaCreateImage(self.vmaAllocator, @ptrCast(&texImgCI), &texImgAllocCI, @ptrCast(&self.textures[i].image), &self.textures[i].allocation, null);

            const texViewCI: vk.ImageViewCreateInfo = .{
                .image = self.textures[i].image,
                .view_type = .@"2d",
                .format = texImgCI.format,
                .subresource_range = .{
                    .aspect_mask = .{ .color = true },
                    .base_array_layer = 0,
                    .base_mip_level = 0,
                    .level_count = ktxTexture.*.numLevels,
                    .layer_count = 1,
                },
                .components = .{
                    .r = .identity,
                    .g = .identity,
                    .b = .identity,
                    .a = .identity,
                },
            };

            self.textures[i].view = try self.device.createImageView(&texViewCI, null);

            // upload
            var imgSrcBuffer: vk.Buffer = .null_handle;
            var imgSrcAllocation: c.VmaAllocation = undefined;
            const imgSrcBufferCI: vk.BufferCreateInfo = .{
                .size = ktxTexture.*.dataSize,
                .usage = .{ .transfer_src = true },
                .sharing_mode = .exclusive,
            };
            const imgSrcAllocCI: c.VmaAllocationCreateInfo = .{
                .flags = c.VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | c.VMA_ALLOCATION_CREATE_MAPPED_BIT,
                .usage = c.VMA_MEMORY_USAGE_AUTO,
            };
            var imgSrcAllocInfo: c.VmaAllocationInfo = undefined;

            var imgSrcBufferC: c.VkBuffer = undefined;

            _ = c.vmaCreateBuffer(self.vmaAllocator, @ptrCast(&imgSrcBufferCI), &imgSrcAllocCI, &imgSrcBufferC, &imgSrcAllocation, &imgSrcAllocInfo);
            defer c.vmaDestroyBuffer(self.vmaAllocator, gfx.toC(imgSrcBuffer), imgSrcAllocation);

            imgSrcBuffer = gfx.fromC(vk.Buffer, imgSrcBufferC);

            const dst: [*]u8 = @ptrCast(imgSrcAllocInfo.pMappedData.?);
            const src: [*]const u8 = @ptrCast(ktxTexture.*.pData);
            @memcpy(dst[0..ktxTexture.*.dataSize], src[0..ktxTexture.*.dataSize]);

            const fenceOneTimeCI: vk.FenceCreateInfo = .{};
            const fenceOneTime = try self.device.createFence(&fenceOneTimeCI, null);
            defer self.device.destroyFence(fenceOneTime, null);

            const cbOneTimeAI: vk.CommandBufferAllocateInfo = .{
                .command_pool = self.commandPool,
                .command_buffer_count = 1,
                .level = .primary,
            };
            var cbOneTime: vk.CommandBuffer = .null_handle;
            try self.device.allocateCommandBuffers(&cbOneTimeAI, @ptrCast(&cbOneTime));
            defer self.device.freeCommandBuffers(self.commandPool, @ptrCast(&cbOneTime));

            const cbOneTimeBI: vk.CommandBufferBeginInfo = .{
                .flags = .{ .one_time_submit = true },
            };

            try self.device.beginCommandBuffer(cbOneTime, &cbOneTimeBI);

            const barrierTexImage: vk.ImageMemoryBarrier2 = .{
                .src_stage_mask = .{},
                .src_access_mask = .{},

                .dst_stage_mask = .{ .all_transfer = true },
                .dst_access_mask = .{ .transfer_write = true },
                .old_layout = .undefined,
                .new_layout = .transfer_dst_optimal,
                .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
                .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
                .image = self.textures[i].image,
                .subresource_range = .{
                    .aspect_mask = .{ .color = true },
                    .level_count = ktxTexture.*.numLevels,
                    .layer_count = 1,
                    .base_array_layer = 0,
                    .base_mip_level = 0,
                },
            };
            var barrierTexInfo: vk.DependencyInfo = .{
                .image_memory_barrier_count = 1,
                .p_image_memory_barriers = @ptrCast(&barrierTexImage),
            };
            self.device.cmdPipelineBarrier2(cbOneTime, &barrierTexInfo);

            var copyRegions: std.ArrayList(vk.BufferImageCopy) = .empty;
            defer copyRegions.deinit(self.allocator);

            var j: u32 = 0;
            while (j < ktxTexture.*.numLevels) : (j += 1) {
                var mipOffset: c.ktx_size_t = 0;
                const ret: c_uint = ktxTexture.*.vtbl.*.GetImageOffset.?(ktxTexture, j, 0, 0, &mipOffset);
                std.debug.assert(ret == c.KTX_SUCCESS);

                try copyRegions.append(self.allocator, .{
                    .buffer_offset = mipOffset,
                    .buffer_row_length = 0,
                    .buffer_image_height = 0,
                    .image_subresource = .{
                        .aspect_mask = .{ .color = true },
                        .mip_level = j,
                        .base_array_layer = 0,
                        .layer_count = 1,
                    },
                    .image_offset = .{ .x = 0, .y = 0, .z = 0 },
                    .image_extent = .{
                        .width = ktxTexture.*.baseWidth >> @intCast(j),
                        .height = ktxTexture.*.baseHeight >> @intCast(j),
                        .depth = 1,
                    },
                });
            }

            self.device.cmdCopyBufferToImage(
                cbOneTime,
                imgSrcBuffer,
                self.textures[i].image,
                .transfer_dst_optimal,
                copyRegions.items,
            );

            var barrierTexRead: vk.ImageMemoryBarrier2 = .{
                .src_stage_mask = .{ .all_transfer = true },
                .src_access_mask = .{ .transfer_write = true },
                .dst_stage_mask = .{ .fragment_shader = true },
                .dst_access_mask = .{ .shader_read = true },
                .old_layout = .transfer_dst_optimal,
                .new_layout = .read_only_optimal,
                .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
                .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
                .image = self.textures[i].image,
                .subresource_range = .{
                    .aspect_mask = .{ .color = true },
                    .base_mip_level = 0,
                    .level_count = ktxTexture.*.numLevels,
                    .base_array_layer = 0,
                    .layer_count = 1,
                },
            };
            barrierTexInfo.p_image_memory_barriers = @ptrCast(&barrierTexRead);
            self.device.cmdPipelineBarrier2(cbOneTime, &barrierTexInfo);

            try self.device.endCommandBuffer(cbOneTime);

            const cbOneTimeSubmitInfo: vk.CommandBufferSubmitInfo = .{
                .command_buffer = cbOneTime,
                .device_mask = 0,
            };
            const oneTimeSI: vk.SubmitInfo2 = .{
                .command_buffer_info_count = 1,
                .p_command_buffer_infos = @ptrCast(&cbOneTimeSubmitInfo),
            };
            try self.device.queueSubmit2(self.graphicsQueue, @ptrCast(&oneTimeSI), fenceOneTime);
            _ = try self.device.waitForFences(@ptrCast(&fenceOneTime), .true, std.math.maxInt(u64));

            const samplerCI: vk.SamplerCreateInfo = .{
                .mag_filter = .linear,
                .min_filter = .linear,
                .mipmap_mode = .linear,
                .address_mode_u = .repeat,
                .address_mode_v = .repeat,
                .address_mode_w = .repeat,
                .mip_lod_bias = 0.0,
                .anisotropy_enable = .true,
                .max_anisotropy = 8.0,
                .compare_enable = .false,
                .compare_op = .never,
                .min_lod = 0.0,
                .max_lod = @floatFromInt(ktxTexture.*.numLevels),
                .border_color = .float_opaque_black,
                .unnormalized_coordinates = .false,
            };
            self.textures[i].sampler = try self.device.createSampler(&samplerCI, null);

            ktxTexture.*.vtbl.*.Destroy.?(ktxTexture);

            try textureDescriptors.append(self.allocator, .{
                .sampler = self.textures[i].sampler,
                .image_view = self.textures[i].view,
                .image_layout = .read_only_optimal,
            });
        }

        // Descriptor (indexing)
        const descVariableFlag: vk.DescriptorBindingFlags = .{ .variable_descriptor_count = true };
        const descBindingFlags: vk.DescriptorSetLayoutBindingFlagsCreateInfo = .{
            .binding_count = 1,
            .p_binding_flags = @ptrCast(&descVariableFlag),
        };
        const descLayoutBindingTex: vk.DescriptorSetLayoutBinding = .{
            .binding = 0,
            .descriptor_type = .combined_image_sampler,
            .descriptor_count = @intCast(self.textures.len),
            .stage_flags = .{ .fragment = true },
            .p_immutable_samplers = null,
        };
        const descLayoutTexCI: vk.DescriptorSetLayoutCreateInfo = .{
            .p_next = &descBindingFlags,
            .binding_count = 1,
            .p_bindings = @ptrCast(&descLayoutBindingTex),
        };
        self.descriptorSetLayoutTex = try self.device.createDescriptorSetLayout(&descLayoutTexCI, null);

        const poolSize: vk.DescriptorPoolSize = .{
            .type = .combined_image_sampler,
            .descriptor_count = @intCast(self.textures.len),
        };
        const descPoolCI: vk.DescriptorPoolCreateInfo = .{
            .max_sets = 1,
            .pool_size_count = 1,
            .p_pool_sizes = @ptrCast(&poolSize),
        };
        self.descriptorPool = try self.device.createDescriptorPool(&descPoolCI, null);

        const variableDescCount: u32 = @intCast(self.textures.len);
        const variableDescCountAI: vk.DescriptorSetVariableDescriptorCountAllocateInfo = .{
            .descriptor_set_count = 1,
            .p_descriptor_counts = @ptrCast(&variableDescCount),
        };
        const texDescSetAlloc: vk.DescriptorSetAllocateInfo = .{
            .p_next = &variableDescCountAI,
            .descriptor_pool = self.descriptorPool,
            .descriptor_set_count = 1,
            .p_set_layouts = @ptrCast(&self.descriptorSetLayoutTex),
        };
        try self.device.allocateDescriptorSets(&texDescSetAlloc, @ptrCast(&self.descriptorSetTex));

        const writeDescSet: vk.WriteDescriptorSet = .{
            .dst_set = self.descriptorSetTex,
            .dst_binding = 0,
            .dst_array_element = 0,
            .descriptor_count = @intCast(textureDescriptors.items.len),
            .descriptor_type = .combined_image_sampler,
            .p_image_info = textureDescriptors.items.ptr,
            .p_buffer_info = undefined,
            .p_texel_buffer_view = undefined,
        };
        self.device.updateDescriptorSets(&.{writeDescSet}, null);
    }

    pub fn initShaderModule(device: vk.DeviceProxy, shaderSrc: [:0]const u8) !vk.ShaderModule {
        const shaderModuleCI: vk.ShaderModuleCreateInfo = .{
            .code_size = shaderSrc.len,
            .p_code = @ptrCast(@alignCast(shaderSrc.ptr)),
        };
        return try device.createShaderModule(&shaderModuleCI, null);
    }

    pub fn initPipeline(self: *Vulkan) !void {
        const pushConstantRange: vk.PushConstantRange = .{
            .size = @sizeOf(vk.DeviceAddress),
            .stage_flags = .{ .vertex = true },
            .offset = 0,
        };

        const pipelineLayoutCI: vk.PipelineLayoutCreateInfo = .{
            .set_layout_count = 1,
            .p_set_layouts = @ptrCast(&self.descriptorSetLayoutTex),
            .push_constant_range_count = 1,
            .p_push_constant_ranges = @ptrCast(&pushConstantRange),
        };

        self.pipelineLayout = try self.device.createPipelineLayout(&pipelineLayoutCI, null);

        const vertexBinding: vk.VertexInputBindingDescription = .{
            .binding = 0,
            .stride = @sizeOf(Vertex),
            .input_rate = .vertex,
        };

        const vertexAttrOne: vk.VertexInputAttributeDescription = .{ .location = 0, .binding = 0, .format = .r32g32b32_sfloat, .offset = 0 };
        const vertexAttrTwo: vk.VertexInputAttributeDescription = .{ .location = 1, .binding = 0, .format = .r32g32b32_sfloat, .offset = @offsetOf(Vertex, "normal") };
        const vertexAttrThree: vk.VertexInputAttributeDescription = .{ .location = 2, .binding = 0, .format = .r32g32_sfloat, .offset = @offsetOf(Vertex, "uv") };
        const vertexAttributes: [3]vk.VertexInputAttributeDescription = .{ vertexAttrOne, vertexAttrTwo, vertexAttrThree };

        const vertexInputState: vk.PipelineVertexInputStateCreateInfo = .{
            .vertex_binding_description_count = 1,
            .p_vertex_binding_descriptions = @ptrCast(&vertexBinding),
            .vertex_attribute_description_count = vertexAttributes.len,
            .p_vertex_attribute_descriptions = &vertexAttributes,
        };

        const inputAssemblyState: vk.PipelineInputAssemblyStateCreateInfo = .{
            .topology = .triangle_list,
            .primitive_restart_enable = .false,
        };

        var shaderStages: std.ArrayList(vk.PipelineShaderStageCreateInfo) = try .initCapacity(self.allocator, 2);
        defer shaderStages.deinit(self.allocator);

        shaderStages.appendAssumeCapacity(.{ .stage = .{ .vertex = true }, .module = self.vertexModule, .p_name = "main" });
        shaderStages.appendAssumeCapacity(.{ .stage = .{ .fragment = true }, .module = self.fragmentModule, .p_name = "main" });

        const viewportState: vk.PipelineViewportStateCreateInfo = .{
            .viewport_count = 1,
            .scissor_count = 1,
        };

        const dynamicStates: [2]vk.DynamicState = .{ .viewport, .scissor };
        const dynamicState: vk.PipelineDynamicStateCreateInfo = .{
            .dynamic_state_count = 2,
            .p_dynamic_states = &dynamicStates,
        };
        const depthStencilState: vk.PipelineDepthStencilStateCreateInfo = .{
            .depth_test_enable = .true,
            .depth_write_enable = .true,
            .depth_compare_op = .less_or_equal,
            .depth_bounds_test_enable = .false,
            .stencil_test_enable = .false,
            .front = .{
                .fail_op = .keep,
                .pass_op = .keep,
                .depth_fail_op = .keep,
                .compare_op = .never,
                .compare_mask = 0,
                .write_mask = 0,
                .reference = 0,
            },
            .back = .{
                .fail_op = .keep,
                .pass_op = .keep,
                .depth_fail_op = .keep,
                .compare_op = .never,
                .compare_mask = 0,
                .write_mask = 0,
                .reference = 0,
            },
            .min_depth_bounds = 0.0,
            .max_depth_bounds = 1.0,
        };
        const renderingCI: vk.PipelineRenderingCreateInfo = .{
            .color_attachment_count = 1,
            .p_color_attachment_formats = @ptrCast(&self.imageFormat),
            .depth_attachment_format = self.depthFormat,
            .view_mask = 0,
            .stencil_attachment_format = .undefined,
        };

        const blendAttachment: vk.PipelineColorBlendAttachmentState = .{
            .color_write_mask = .{
                .r = true,
                .g = true,
                .b = true,
                .a = true,
            },
            .blend_enable = .false,
            .src_color_blend_factor = .zero,
            .dst_color_blend_factor = .zero,
            .color_blend_op = .add,
            .src_alpha_blend_factor = .zero,
            .dst_alpha_blend_factor = .zero,
            .alpha_blend_op = .add,
        };
        const colorBlendState: vk.PipelineColorBlendStateCreateInfo = .{
            .attachment_count = 1,
            .p_attachments = @ptrCast(&blendAttachment),
            .logic_op_enable = .false,
            .logic_op = .copy,
            .blend_constants = .{
                0.0,
                0.0,
                0.0,
                0.0,
            },
        };
        const rasterizationState: vk.PipelineRasterizationStateCreateInfo = .{
            .line_width = 1.0,
            .depth_clamp_enable = .false,
            .depth_bias_clamp = 0.0,
            .depth_bias_constant_factor = 0.0,
            .depth_bias_enable = .false,
            .depth_bias_slope_factor = 0.0,
            .front_face = .counter_clockwise,
            .polygon_mode = .fill,
            .rasterizer_discard_enable = .false,
            .cull_mode = .{},
        };
        const multisampleState: vk.PipelineMultisampleStateCreateInfo = .{
            .rasterization_samples = .{ .@"1" = true },
            .alpha_to_coverage_enable = .false,
            .alpha_to_one_enable = .false,
            .min_sample_shading = 0.0,
            .sample_shading_enable = .false,
        };

        const pipelineCI: vk.GraphicsPipelineCreateInfo = .{
            .p_next = &renderingCI,
            .stage_count = 2,
            .p_stages = shaderStages.items.ptr,
            .p_vertex_input_state = &vertexInputState,
            .p_input_assembly_state = &inputAssemblyState,
            .p_viewport_state = &viewportState,
            .p_rasterization_state = &rasterizationState,
            .p_multisample_state = &multisampleState,
            .p_depth_stencil_state = &depthStencilState,
            .p_color_blend_state = &colorBlendState,
            .p_dynamic_state = &dynamicState,
            .layout = self.pipelineLayout,
            .subpass = 0.0,
            .base_pipeline_index = 0,
        };

        _ = try self.device.createGraphicsPipelines(.null_handle, &.{pipelineCI}, null, @ptrCast(&self.pipeline));
    }

    pub fn recreateSwapchain(self: *Vulkan) !void {
        self.updateSwapchain = false;

        try self.device.deviceWaitIdle();

        var w: c_int = 0;
        var h: c_int = 0;
        _ = c.RGFW_window_getSize(self.window, &w, &h);
        if (w <= 0 or h <= 0) return; // minimized; retry on next frame

        self.surfaceCapabilities = try self.instance.getPhysicalDeviceSurfaceCapabilitiesKHR(self.physicalDevice, self.surface);

        var extent: vk.Extent2D = .{
            .width = self.surfaceCapabilities.current_extent.width,
            .height = self.surfaceCapabilities.current_extent.height,
        };
        if (self.surfaceCapabilities.current_extent.width == 0xFFFFFFFF) {
            extent = .{ .width = @intCast(w), .height = @intCast(h) };
        }

        var swapchainCI: vk.SwapchainCreateInfoKHR = .{
            .surface = self.surface,
            .min_image_count = self.surfaceCapabilities.min_image_count + 1,
            .image_format = self.imageFormat,
            .image_color_space = .srgb_nonlinear_khr,
            .image_extent = extent,
            .image_array_layers = 1,
            .image_usage = .{ .color_attachment = true },
            .pre_transform = .{ .identity_khr = true },
            .composite_alpha = .{ .opaque_khr = true },
            .present_mode = .fifo_khr,
            .image_sharing_mode = .exclusive,
            .clipped = .true,
            .old_swapchain = self.swapchain,
        };

        const newSwapchain = try self.device.createSwapchainKHR(&swapchainCI, null);

        // Rebuild swapchain image views
        for (self.swapchainImageViews) |view| self.device.destroyImageView(view, null);
        self.allocator.free(self.swapchainImageViews);
        self.allocator.free(self.swapchainImages);

        self.swapchainImages = try self.device.getSwapchainImagesAllocKHR(newSwapchain, self.allocator);
        self.swapchainImageViews = try self.allocator.alloc(vk.ImageView, self.swapchainImages.len);
        errdefer self.allocator.free(self.swapchainImageViews);

        for (self.swapchainImages, 0..) |image, i| {
            const viewCI: vk.ImageViewCreateInfo = .{
                .components = .{ .r = .identity, .g = .identity, .b = .identity, .a = .identity },
                .image = image,
                .view_type = .@"2d",
                .format = self.imageFormat,
                .subresource_range = .{
                    .aspect_mask = .{ .color = true },
                    .base_array_layer = 0,
                    .base_mip_level = 0,
                    .level_count = 1,
                    .layer_count = 1,
                },
            };
            self.swapchainImageViews[i] = try self.device.createImageView(&viewCI, null);
        }

        self.device.destroySwapchainKHR(self.swapchain, null);
        self.swapchain = newSwapchain;

        // Rebuild render-complete semaphores (count tracks swapchain image count)
        for (self.renderCompleteSemaphores) |sema| self.device.destroySemaphore(sema, null);
        self.allocator.free(self.renderCompleteSemaphores);

        const semaphoreCI: vk.SemaphoreCreateInfo = .{};
        var newSemas: std.ArrayList(vk.Semaphore) = try .initCapacity(self.allocator, self.swapchainImages.len);
        defer newSemas.deinit(self.allocator);
        for (0..self.swapchainImages.len) |_| {
            newSemas.appendAssumeCapacity(try self.device.createSemaphore(&semaphoreCI, null));
        }
        self.renderCompleteSemaphores = try newSemas.toOwnedSlice(self.allocator);

        // Rebuild depth image (+ view)
        self.device.destroyImageView(self.depthImageView, null);
        c.vmaDestroyImage(self.vmaAllocator, gfx.toC(self.depthImage), self.depthImageAllocation);

        const depthImageCI: vk.ImageCreateInfo = .{
            .image_type = .@"2d",
            .format = self.depthFormat,
            .extent = .{ .width = extent.width, .height = extent.height, .depth = 1 },
            .mip_levels = 1,
            .array_layers = 1,
            .samples = .{ .@"1" = true },
            .tiling = .optimal,
            .usage = .{ .depth_stencil_attachment = true },
            .initial_layout = .undefined,
            .sharing_mode = .exclusive,
        };
        const allocCI: c.VmaAllocationCreateInfo = .{
            .flags = c.VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT,
            .usage = c.VMA_MEMORY_USAGE_AUTO,
        };
        _ = c.vmaCreateImage(self.vmaAllocator, @ptrCast(&depthImageCI), &allocCI, @ptrCast(&self.depthImage), &self.depthImageAllocation, null);

        const depthViewCI: vk.ImageViewCreateInfo = .{
            .image = self.depthImage,
            .view_type = .@"2d",
            .format = self.depthFormat,
            .components = .{
                .r = .identity,
                .g = .identity,
                .b = .identity,
                .a = .identity,
            },
            .subresource_range = .{
                .aspect_mask = .{ .depth = true },
                .base_mip_level = 0,
                .base_array_layer = 0,
                .level_count = 1,
                .layer_count = 1,
            },
        };
        self.depthImageView = try self.device.createImageView(&depthViewCI, null);
    }
};

var frameIndex: u32 = 0;

pub fn renderLoop(self: *Vulkan) !void {
    var lastTime = std.Io.Clock.awake.now(self.io).toMilliseconds();
    var quit = false;

    while (!quit) {
        // Wait on fence
        _ = try self.device.waitForFences(@ptrCast(&self.fences[frameIndex]), .true, std.math.maxInt(u64));
        try self.device.resetFences(@ptrCast(&self.fences[frameIndex]));

        // Acquire next image
        const res = try self.device.acquireNextImageKHR(self.swapchain, std.math.maxInt(u64), self.imageAcquiredSemaphores[frameIndex], .null_handle);
        if (res.result == vk.Result.error_out_of_date_khr) {
            self.updateSwapchain = true;
            continue;
        }

        self.imageIndex = res.image_index;

        // Update shader data
        var w: c_int = 0;
        var h: c_int = 0;
        _ = c.RGFW_window_getSize(self.window, &w, &h);

        // guard against a minimized/zero-sized window
        if (w <= 0 or h <= 0) continue;

        const aspect = @as(f32, @floatFromInt(w)) / @as(f32, @floatFromInt(h));
        const fovy_rad: f32 = 45.0 * std.math.pi / 180.0; // glm::radians(45.0f)

        self.shaderData.projection = perspective(fovy_rad, aspect, 0.1, 32.0);
        self.shaderData.view = translate(self.camPos);

        var i: usize = 0;
        while (i < 3) : (i += 1) {
            const i_f: f32 = @floatFromInt(i);
            const instancePos = [3]f32{ (i_f - 1.0) * 3.0, 0.0, 0.0 };
            const rot = mat4FromQuat(quatFromEuler(self.objectRotations[i]));
            self.shaderData.model[i] = mat4Mul(translate(instancePos), rot);
        }

        const dst: [*]u8 = @ptrCast(self.shaderDataBuffers[frameIndex].allocationInfo.pMappedData.?);
        @memcpy(dst[0..@sizeOf(ShaderData)], std.mem.asBytes(&self.shaderData));

        // Record command buffer
        const cb = self.commandBuffers[frameIndex];
        try self.device.resetCommandBuffer(cb, .{});

        const cbBI: vk.CommandBufferBeginInfo = .{
            .flags = .{ .one_time_submit = true },
        };
        try self.device.beginCommandBuffer(cb, &cbBI);

        const outputBarrierOne: vk.ImageMemoryBarrier2 = .{
            .src_stage_mask = .{ .color_attachment_output = true },
            .src_access_mask = .{},
            .dst_stage_mask = .{ .color_attachment_output = true },
            .dst_access_mask = .{ .color_attachment_read = true, .color_attachment_write = true },
            .old_layout = .undefined,
            .new_layout = .attachment_optimal,
            .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .image = self.swapchainImages[self.imageIndex],
            .subresource_range = .{
                .aspect_mask = .{ .color = true },
                .layer_count = 1,
                .level_count = 1,
                .base_array_layer = 0,
                .base_mip_level = 0,
            },
        };

        const outputBarrierTwo: vk.ImageMemoryBarrier2 = .{
            .src_stage_mask = .{ .late_fragment_tests = true },
            .src_access_mask = .{ .depth_stencil_attachment_write = true },
            .dst_stage_mask = .{ .early_fragment_tests = true },
            .dst_access_mask = .{ .depth_stencil_attachment_write = true },
            .old_layout = .undefined,
            .new_layout = .attachment_optimal,
            .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .image = self.depthImage,
            .subresource_range = .{
                .aspect_mask = .{ .depth = true, .stencil = true },
                .level_count = 1,
                .layer_count = 1,
                .base_array_layer = 0,
                .base_mip_level = 0,
            },
        };

        var outputBarriers: [2]vk.ImageMemoryBarrier2 = .{ outputBarrierOne, outputBarrierTwo };
        var barrierDependencyInfo: vk.DependencyInfo = .{
            .image_memory_barrier_count = outputBarriers.len,
            .p_image_memory_barriers = &outputBarriers,
        };
        self.device.cmdPipelineBarrier2(cb, &barrierDependencyInfo);

        var colorAttachmentInfo: vk.RenderingAttachmentInfo = .{
            .image_view = self.swapchainImageViews[self.imageIndex],
            .image_layout = .attachment_optimal,
            .load_op = .clear,
            .store_op = .store,
            .clear_value = .{ .color = .{ .float_32 = .{ 0.0, 0.0, 0.0, 1.0 } } },
            .resolve_mode = .{},
            .resolve_image_layout = .undefined,
        };
        var depthAttachmentInfo: vk.RenderingAttachmentInfo = .{
            .image_view = self.depthImageView,
            .image_layout = .attachment_optimal,
            .load_op = .clear,
            .store_op = .dont_care,
            .clear_value = .{
                .depth_stencil = .{
                    .depth = 1.0,
                    .stencil = 0.0,
                },
            },
            .resolve_mode = .{},
            .resolve_image_layout = .undefined,
        };

        const renderingInfo: vk.RenderingInfo = .{
            .render_area = .{
                .extent = .{
                    .width = @intCast(w),
                    .height = @intCast(h),
                },
                .offset = .{
                    .x = 0,
                    .y = 0,
                },
            },
            .layer_count = 1,
            .color_attachment_count = 1,
            .p_color_attachments = @ptrCast(&colorAttachmentInfo),
            .p_depth_attachment = @ptrCast(&depthAttachmentInfo),
            .view_mask = 0,
        };
        self.device.cmdBeginRendering(cb, &renderingInfo);

        const vp: vk.Viewport = .{
            .x = 0,
            .y = 0,
            .width = @floatFromInt(w),
            .height = @floatFromInt(h),
            .min_depth = 0.0,
            .max_depth = 1.0,
        };
        self.device.cmdSetViewport(cb, 0, &.{vp});

        const scissor: vk.Rect2D = .{
            .extent = .{
                .width = @intCast(w),
                .height = @intCast(h),
            },
            .offset = .{
                .x = 0,
                .y = 0,
            },
        };
        self.device.cmdSetScissor(cb, 0, &.{scissor});

        self.device.cmdBindPipeline(cb, .graphics, self.pipeline);
        self.device.cmdBindDescriptorSets(cb, .graphics, self.pipelineLayout, 0, &.{self.descriptorSetTex}, null);
        self.device.cmdBindVertexBuffers(cb, 0, &.{self.vBuffer}, &.{@as(vk.DeviceSize, 0)});
        self.device.cmdBindIndexBuffer(cb, self.vBuffer, self.vBufferSize, .uint16);

        self.device.cmdPushConstants(cb, self.pipelineLayout, .{ .vertex = true }, 0, @sizeOf(vk.DeviceAddress), &self.shaderDataBuffers[frameIndex].deviceAddress);

        self.device.cmdDrawIndexed(cb, self.indexCount, 3, 0, 0, 0);

        self.device.cmdEndRendering(cb);

        var presentBarrier: vk.ImageMemoryBarrier2 = .{
            .src_stage_mask = .{ .color_attachment_output = true },
            .src_access_mask = .{ .color_attachment_write = true },
            .dst_stage_mask = .{ .color_attachment_output = true },
            .dst_access_mask = .{},
            .old_layout = .attachment_optimal,
            .new_layout = .present_src_khr,
            .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .image = self.swapchainImages[self.imageIndex],
            .subresource_range = .{
                .aspect_mask = .{ .color = true },
                .level_count = 1,
                .layer_count = 1,
                .base_array_layer = 0,
                .base_mip_level = 0,
            },
        };
        var presentDependencyInfo: vk.DependencyInfo = .{
            .image_memory_barrier_count = 1,
            .p_image_memory_barriers = @ptrCast(&presentBarrier),
        };
        self.device.cmdPipelineBarrier2(cb, &presentDependencyInfo);

        try self.device.endCommandBuffer(cb);

        // Submit command buffer
        var waitSemaphoreInfo: vk.SemaphoreSubmitInfo = .{
            .semaphore = self.imageAcquiredSemaphores[frameIndex],
            .stage_mask = .{ .color_attachment_output = true },
            .value = 0,
            .device_index = 0,
        };
        var commandBufferSubmitInfo: vk.CommandBufferSubmitInfo = .{
            .command_buffer = cb,
            .device_mask = 0,
        };
        var signalSemaphoreInfo: vk.SemaphoreSubmitInfo = .{
            .semaphore = self.renderCompleteSemaphores[self.imageIndex],
            .stage_mask = .{ .color_attachment_output = true },
            .value = 0,
            .device_index = 0,
        };
        const submitInfo: vk.SubmitInfo2 = .{
            .wait_semaphore_info_count = 1,
            .p_wait_semaphore_infos = @ptrCast(&waitSemaphoreInfo),
            .command_buffer_info_count = 1,
            .p_command_buffer_infos = @ptrCast(&commandBufferSubmitInfo),
            .signal_semaphore_info_count = 1,
            .p_signal_semaphore_infos = @ptrCast(&signalSemaphoreInfo),
        };
        try self.device.queueSubmit2(self.graphicsQueue, &.{submitInfo}, self.fences[frameIndex]);

        frameIndex = (frameIndex + 1) % maxFramesInFlight;

        // Present image
        var presentInfo: vk.PresentInfoKHR = .{
            .wait_semaphore_count = 1,
            .p_wait_semaphores = @ptrCast(&self.renderCompleteSemaphores[self.imageIndex]),
            .swapchain_count = 1,
            .p_swapchains = @ptrCast(&self.swapchain),
            .p_image_indices = @ptrCast(&self.imageIndex),
        };
        const queuePresentRes = try self.device.queuePresentKHR(self.graphicsQueue, &presentInfo);
        if (queuePresentRes == vk.Result.error_out_of_date_khr) {
            self.updateSwapchain = true;
            continue;
        }

        // Poll events
        const ms_diff = std.Io.Clock.awake.now(self.io).toMilliseconds() - lastTime;
        const elapsedTime: f32 = @as(f32, @floatFromInt(ms_diff)) / 1000.0;
        lastTime = std.Io.Clock.awake.now(self.io).toMilliseconds();

        var event: c.RGFW_event = undefined;
        while (c.RGFW_window_checkEvent(self.window, &event) != 0) {
            switch (event.type) {
                c.RGFW_windowClose => {
                    quit = true;
                },
                c.RGFW_keyPressed => {
                    if (event.key.value == c.RGFW_keyEscape) {
                        quit = true;
                    } else if (event.key.value == c.RGFW_keyPadPlus or event.key.value == c.RGFW_keyEquals) {
                        self.shaderData.selected = if (self.shaderData.selected < 2) self.shaderData.selected + 1 else 0;
                    } else if (event.key.value == c.RGFW_keyPadMinus or event.key.value == c.RGFW_keyMinus) {
                        self.shaderData.selected = if (self.shaderData.selected > 0) self.shaderData.selected - 1 else 2;
                    }
                },
                c.RGFW_mouseRawMotion => {
                    if (c.RGFW_isMouseDown(c.RGFW_mouseLeft) != 0) {
                        //self.objectRotations[self.shaderData.selected][0] -= event.mouse.vecY * elapsedTime;
                        //self.objectRotations[self.shaderData.selected][1] += event.mouse.vecX * elapsedTime;

                        self.objectRotations[self.shaderData.selected][0] -= event.delta.y * elapsedTime;
                        self.objectRotations[self.shaderData.selected][1] += event.delta.x * elapsedTime;
                    }
                },
                c.RGFW_mouseScroll => {
                    self.camPos[2] += event.delta.y * elapsedTime * 10.0;
                },
                c.RGFW_windowResized => {
                    self.updateSwapchain = true;
                },
                else => {},
            }
        }

        if (self.updateSwapchain) {
            try self.recreateSwapchain();
        }
    }
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var app: Vulkan = undefined;
    app.allocator = gpa;
    app.io = io;

    try app.init();
    defer app.deinit();

    try renderLoop(&app);
}
