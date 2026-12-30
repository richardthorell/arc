#ifndef ARC_VERTEX_FRAME_GLSL
#define ARC_VERTEX_FRAME_GLSL

vec3 arc_safe_direction(vec3 value, vec3 fallback)
{
    float squared_length = dot(value, value);
    return squared_length > 1.0e-20 && !isinf(squared_length)
               ? value * inversesqrt(squared_length) : fallback;
}

// All raster and visibility paths use inverse transpose for normals, forward
// transforms for tangents, and determinant sign for tangent-frame handedness.
// A collapsed transform has no inverse; retain the local normal in that case.
void arc_transform_vertex_frame(mat3 model, vec3 local_normal, vec4 local_tangent,
                                out vec3 normal, out vec4 tangent)
{
    float scale = max(max(length(model[0]), length(model[1])), length(model[2]));
    mat3 basis = model / max(scale, 1.0e-20);
    mat3 cofactor = mat3(cross(basis[1], basis[2]), cross(basis[2], basis[0]), cross(basis[0], basis[1]));
    float det = dot(basis[0], cofactor[0]);
    vec3 fallback = arc_safe_direction(local_normal, vec3(0.0, 0.0, 1.0));
    normal = abs(det) > 1.0e-8 ? arc_safe_direction(cofactor * local_normal * sign(det), fallback) : fallback;
    vec3 transformed_tangent = basis * local_tangent.xyz;
    vec3 axis = abs(normal.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);
    vec3 tangent_fallback = normalize(cross(axis, normal));
    tangent = vec4(arc_safe_direction(transformed_tangent - normal * dot(normal, transformed_tangent),
                                      tangent_fallback), local_tangent.w * (det < 0.0 ? -1.0 : 1.0));
}

#endif
