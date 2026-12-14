const std = @import("std");

fn generateWaylandProtocols(b: *std.Build, exe: *std.Build.Step.Compile, header_path: []const u8) !void {
    const allocator = b.allocator;

    // 1. Read the header so we can scan it for #include "xxx.h"
    const source = try std.fs.cwd().readFileAlloc(allocator, header_path, 10 * 1024 * 1024);

    // 2. Ask pkg-config where wayland-protocols XML files live
    const pkgdatadir = blk: {
        const result = try std.process.Child.run(.{
            .allocator = allocator,
            .argv = &.{ "pkg-config", "--variable=pkgdatadir", "wayland-protocols" },
        });
        break :blk std.mem.trim(u8, result.stdout, " \n\r\t");
    };

    var protocol_dir = try std.fs.openDirAbsolute(pkgdatadir, .{ .iterate = true });
    defer protocol_dir.close();

    // 3. Index every *.xml under that tree by filename
    var xml_paths = std.StringHashMap([]const u8).init(allocator);
    var walker = try protocol_dir.walk(allocator);
    defer walker.deinit();
    while (try walker.next()) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.basename, ".xml")) continue;
        const full_path = try std.fs.path.join(allocator, &.{ pkgdatadir, entry.path });
        try xml_paths.put(try allocator.dupe(u8, entry.basename), full_path);
    }

    // 4. Scan RGFW.h for every quoted #include "xxx.h"
    var seen = std.StringHashMap(void).init(allocator);
    var idx: usize = 0;
    while (std.mem.indexOfPos(u8, source, idx, "#include \"")) |pos| {
        const start = pos + "#include \"".len;
        const end = std.mem.indexOfPos(u8, source, start, "\"") orelse break;
        const inc = source[start..end];
        idx = end + 1;

        if (!std.mem.endsWith(u8, inc, ".h") or seen.contains(inc)) continue;
        try seen.put(inc, {});

        const base = inc[0 .. inc.len - 2];
        const xml_name = try std.fmt.allocPrint(allocator, "{s}.xml", .{base});
        const xml_path = xml_paths.get(xml_name) orelse continue; // not a protocol header — skip

        const gen_header = b.addSystemCommand(&.{ "wayland-scanner", "client-header", xml_path });
        const header_out = gen_header.addOutputFileArg(inc);

        const gen_src = b.addSystemCommand(&.{ "wayland-scanner", "private-code", xml_path });
        const c_name = try std.fmt.allocPrint(allocator, "{s}.c", .{base});
        const src_out = gen_src.addOutputFileArg(c_name);

        exe.addIncludePath(header_out.dirname());
        exe.addCSourceFile(.{ .file = src_out, .flags = &.{} });
    }
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    //const optimize = b.standardOptimizeOption(.{});
    const optimize: std.builtin.Optimize = .safe;

    const translate_c = b.addTranslateC(.{
        .root_source_file = b.path("src/c.h"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });

    translate_c.linkSystemLibrary("X11", .{});
    translate_c.linkSystemLibrary("Xrandr", .{});
    translate_c.linkSystemLibrary("vulkan", .{});
    translate_c.linkSystemLibrary("ktx", .{});

    const vulkan = b.dependency("vulkan", .{
        .registry = b.dependency("vulkan_headers", .{}).path("registry/vk.xml"),
    }).module("vulkan-zig");

    // materialize generated sources into src/generated, for ZLS + fast builds
    const update_gen = b.addUpdateSourceFiles();
    update_gen.addCopyFileToSource(translate_c.getOutput(), "src/generated/c.zig");
    update_gen.addCopyFileToSource(vulkan.root_source_file.?, "src/generated/vk.zig");

    const update_step = b.step("bindgen", "Regenerate src/generated/{c,vk}.zig");
    update_step.dependOn(&update_gen.step);

    // normal build reads the checked-in files directly, no clang/codegen involved
    const c_module = b.createModule(.{
        .root_source_file = b.path("src/generated/c.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    c_module.linkSystemLibrary("X11", .{});
    c_module.linkSystemLibrary("Xrandr", .{});
    c_module.linkSystemLibrary("vulkan", .{});
    c_module.linkSystemLibrary("ktx", .{});

    const vk_module = b.createModule(.{
        .root_source_file = b.path("src/generated/vk.zig"),
        .target = target,
        .optimize = optimize,
    });

    const exe = b.addExecutable(.{
        .name = "how2vulkan",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .link_libcpp = true,
            .imports = &.{
                //.{ .name = "c", .module = translate_c.createModule() },
                .{ .name = "c", .module = c_module },
                .{ .name = "vulkan", .module = vk_module },
            },
        }),
    });

    exe.root_module.pic = true;
    //exe.root_module.linkSystemLibrary("vulkan", .{});

    // 1. Setup Shader Compilation Commands
    const compile_vert = b.addSystemCommand(&.{ "glslc", "--target-env=vulkan1.2", "-o" });
    const vert_spv = compile_vert.addOutputFileArg("vert.spv");
    compile_vert.addFileArg(b.path("src/shaders/shader.vert"));

    const compile_frag = b.addSystemCommand(&.{ "glslc", "--target-env=vulkan1.2", "-o" });
    const frag_spv = compile_frag.addOutputFileArg("frag.spv");
    compile_frag.addFileArg(b.path("src/shaders/shader.frag"));

    // 2-4: unchanged — WriteFiles + shaders.zig embed
    const wf = b.addWriteFiles();
    _ = wf.addCopyFile(vert_spv, "vert.spv");
    _ = wf.addCopyFile(frag_spv, "frag.spv");

    const shaders_zig = wf.add("shaders.zig",
        \\pub const vert align(4) = @embedFile("vert.spv").*;
        \\pub const frag align(4) = @embedFile("frag.spv").*;
    );

    exe.root_module.addImport("shaders", b.createModule(.{
        .root_source_file = shaders_zig,
    }));

    //exe.root_module.addImport("vulkan", vulkan);

    const artifacts = [_]*std.Build.Step.Compile{exe};

    for (artifacts) |art| {
        art.root_module.addIncludePath(b.path("src"));

        art.root_module.addCSourceFile(.{
            .file = b.path("src/include.c"),
            .flags = &[_][]const u8{"-std=c99"},
        });

        art.root_module.addCSourceFile(.{
            .file = b.path("src/include.cpp"),
            .flags = &[_][]const u8{"-std=c++17"}, // VMA requires C++14 or newer
        });
    }

    //const spirv_target = b.resolveTargetQuery(.{
    //    .cpu_arch = .spirv64,
    //    .cpu_model = .{ .explicit = &std.Target.spirv.cpu.vulkan_v1_2 },
    //    .os_tag = .vulkan,
    //    .ofmt = .spirv,
    //});

    //const vertex = compileZigShader(
    //    b,
    //    spirv_target,
    //    optimize,
    //    b.path("src/gpu/vertex.zig"),
    //    "vertex",
    //);
    //exe.root_module.addAnonymousImport("vertex", .{ .root_source_file = vertex });

    //const fragment = compileZigShader(
    //    b,
    //    spirv_target,
    //    optimize,
    //    b.path("src/gpu/fragment.zig"),
    //    "fragment",
    //);
    //exe.root_module.addAnonymousImport("fragment", .{ .root_source_file = fragment });

    //generateWaylandProtocols(b, exe, "src/RGFW.h") catch |err| {
    //    std.debug.panic("failed generating wayland protocol bindings: {s}", .{@errorName(err)});
    //};

    b.installArtifact(exe);

    const run_step = b.step("run", "Run the main app");
    const run_cmd = b.addRunArtifact(exe);
    run_step.dependOn(&run_cmd.step);

    run_cmd.addPassthruArgs();
}

fn compileZigShader(
    b: *std.Build,
    spirv_target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    src: std.Build.LazyPath,
    name: []const u8,
) std.Build.LazyPath {
    const shader = b.addExecutable(.{
        .name = name,
        .root_module = b.createModule(.{
            .root_source_file = src,
            .target = spirv_target,
            .optimize = optimize,
        }),
    });
    return shader.getEmittedBin();
}
