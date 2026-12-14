#version 450
#extension GL_EXT_nonuniform_qualifier : enable

// ---- interpolated inputs (match vertex outputs by location) ----
layout(location = 0) in vec3 v_normal;
layout(location = 1) in vec2 v_uv;
layout(location = 2) in vec3 v_factor;
layout(location = 3) in vec3 v_light_vec;
layout(location = 4) in vec3 v_view_vec;
layout(location = 5) flat in uint v_instance_index;

layout(location = 0) out vec4 f_color;

// Three combined image samplers, non-uniformly indexed by instance.
layout(set = 0, binding = 0) uniform sampler2D textures[3];

void main() {
    uint tex_index = nonuniformEXT(v_instance_index);
    vec4 sampled = texture(textures[tex_index], v_uv);
    vec3 tex_rgb = sampled.rgb;

    // Phong lighting (view space, set up by the vertex stage).
    vec3 N = normalize(v_normal);
    vec3 L = normalize(v_light_vec);
    vec3 V = normalize(v_view_vec);
    vec3 R = reflect(-L, N);

    float diffuse = max(dot(N, L), 0.0025);

    // specular = pow(dot(R,V)^16 * 0.75 via repeated squaring.
    float sd = max(dot(R, V), 0.0);
    float s2  = sd * sd;
    float s4  = s2 * s2;
    float s8  = s4 * s4;
    float s16 = s8 * s8;
    float specular = s16 * 0.75;

    vec3 color = tex_rgb * v_factor;
    vec3 lit = vec3(diffuse) * color + vec3(specular);

    f_color = vec4(lit, 1.0);
}
