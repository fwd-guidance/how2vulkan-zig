#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

// ---- vertex inputs (match host vertex layout, locations 0-2) ----
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;

// ---- vertex outputs (locations must match fragment inputs) ----
layout(location = 0) out vec3 v_normal;
layout(location = 1) out vec2 v_uv;
layout(location = 2) out vec3 v_factor;
layout(location = 3) out vec3 v_light_vec;
layout(location = 4) out vec3 v_view_vec;
layout(location = 5) flat out uint v_instance_index;

// Host pushes exactly @sizeOf(vk.DeviceAddress) = 8 bytes.
layout(push_constant) uniform PushConstants {
    uint64_t shaderDataAddress;
} pc;

// Buffer reference into the per-frame ShaderData (physical storage buffer).
// std430 column-major matches the host's mat4 = [4]v4f32 exactly.
layout(buffer_reference, std430) readonly buffer ShaderData {
    mat4  projection;
    mat4  view;
    mat4  model[3];
    vec4  light_pos;
    uint  selected;
};

void main() {
    ShaderData sd = ShaderData(pc.shaderDataAddress);

    uint instance = gl_InstanceIndex;
    mat4 model = sd.model[instance];
    mat4 vm = sd.view * model;

    v_normal = mat3(vm) * a_normal;
    v_uv = a_uv;

    vec4 pos = vec4(a_pos, 1.0);
    vec4 world = model * pos;
    vec4 frag_pos = sd.view * world;
    gl_Position = sd.projection * frag_pos;

    float factor = (sd.selected == instance) ? 3.0 : 1.0;
    v_factor = vec3(factor);
    v_instance_index = instance;

    vec4 light = sd.light_pos;
    v_light_vec = light.xyz - frag_pos.xyz;
    v_view_vec = -frag_pos.xyz;
}
