#include "Camera.h"
#include <arc/scene/camera.h>
#include <cmath>
#include <iostream>

int main()
{
    using namespace arc;
    for (const float yaw : {-2.8f, -1.0303768f, 0.0f, 0.7f, 2.5f})
        for (const float pitch : {-1.2f, -0.0855378f, 0.0f, 0.8f})
        {
            scene::transform_component transform;
            transform.set_position({-9.0f, 1.8f, 2.0f});
            transform.set_rotation(Bistro::camera_rotation(yaw, pitch));
            const math::vector3f direction{-std::sin(yaw) * std::cos(pitch), std::sin(pitch),
                                           -std::cos(yaw) * std::cos(pitch)};
            const auto rotated = math::rotate(transform.rotation, math::vector3f{0, 0, -1});
            if (math::length(rotated - direction) > 0.0001f) return 1;
            scene::camera_view view;
            if (!scene::make_camera_view({}, transform, {.width = 1920, .height = 1080}, view)) return 2;
            scene::projected_point point;
            if (!scene::world_to_screen(view, transform.position + direction * 10.0f, point) || !point.in_front ||
                std::abs(point.screen[0] - 960.0f) > 0.01f || std::abs(point.screen[1] - 540.0f) > 0.01f)
                return 3;
        }
    std::cout << "Bistro camera rotation and projection: 20 views passed\n";
}
