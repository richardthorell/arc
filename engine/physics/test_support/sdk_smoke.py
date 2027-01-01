"""Link and run ARC physics from a relocated installed SDK, without Jolt headers."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sdk, configuration, cmake = sys.argv[1:]
with tempfile.TemporaryDirectory(prefix="ARC relocated physics SDK ") as temporary:
    root = Path(temporary)
    installed = root / "sdk"
    shutil.copytree(sdk, installed)
    source = root / "consumer"
    source.mkdir()
    (source / "CMakeLists.txt").write_text('''cmake_minimum_required(VERSION 3.25)
project(PhysicsConsumer LANGUAGES CXX)
find_package(ARC CONFIG REQUIRED COMPONENTS Physics)
add_executable(physics-consumer main.cpp)
target_link_libraries(physics-consumer PRIVATE ARC::physics)
''')
    (source / "main.cpp").write_text('''#include <arc/physics/backend.h>
int main() {
    auto backend = arc::physics::create_jolt_backend();
    if (!backend) return 1;
    auto created = backend->create_world({});
    if (!created) return 2;
    auto world = std::move(created).value();
    backend.reset();
    auto shape = world->create_shape(arc::physics::box_shape{{10, 0.5f, 10}});
    if (!shape || !world->create_static_body(shape.value(), {{0, -0.5f, 0}})) return 3;
    auto character = world->create_character({}, {0, 0.1f, 0});
    if (!character) return 4;
    for (int i = 0; i < 120; ++i) if (!world->advance(1.0 / 60.0)) return 5;
    return world->character(character.value())->grounded ? 0 : 6;
}
''')
    build = root / "build"
    commands = [
        [cmake, "-S", str(source), "-B", str(build), "-DCMAKE_PREFIX_PATH=" + str(installed),
         "-DCMAKE_BUILD_TYPE=" + configuration],
        [cmake, "--build", str(build), "--config", configuration, "--parallel", "2"],
    ]
    for command in commands:
        subprocess.run(command, check=True, timeout=300)
    executable = build / ("physics-consumer.exe" if sys.platform == "win32" else "physics-consumer")
    if not executable.exists():
        executable = build / configuration / executable.name
    subprocess.run([str(executable)], check=True, timeout=30)
    assert (installed / "share/arc/licenses/Jolt-LICENSE.txt").is_file()
    print("Relocated installed-SDK physics linked and grounded a character")
