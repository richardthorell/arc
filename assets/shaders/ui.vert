#version 450
layout(location = 0) in vec2 position;
layout(location = 1) in vec2 texcoord;
layout(location = 2) in vec4 color;
layout(location = 0) out vec2 out_uv;
layout(location = 1) out vec4 out_color;
layout(push_constant) uniform Constants { vec2 inverse_extent; } constants;
void main()
{
    gl_Position = vec4(position * constants.inverse_extent * 2.0 - 1.0, 0.0, 1.0);
    out_uv = texcoord;
    out_color = color;
}
