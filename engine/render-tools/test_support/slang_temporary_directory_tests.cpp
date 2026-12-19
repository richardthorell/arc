#include <arc/render_tools/render_tools.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

int main(int argc, char** argv)
{
    if (argc == 2 && std::string_view(argv[1]) == "-version")
    {
        std::cout << "Slang 2026.14.1\n";
        return 0;
    }
#if defined(_WIN32)
    const auto process = _getpid();
#else
    const auto process = getpid();
#endif
    const auto executable = std::filesystem::absolute(argv[0]);
    const auto temporary = std::filesystem::temp_directory_path();
    std::filesystem::path root;
    for (unsigned attempt = 0; attempt < 64; ++attempt)
    {
        const auto candidate =
            temporary / ("arc-slang-ownership-" + std::to_string(process) + "-" + std::to_string(attempt));
        if (std::filesystem::create_directory(candidate))
        {
            root = candidate;
            break;
        }
    }
    if (root.empty()) return 1;
    struct cleanup
    {
        std::filesystem::path root;
        ~cleanup()
        {
            std::error_code error;
            std::filesystem::remove_all(root, error);
        }
    } remove_root{root};
#if defined(_WIN32)
    if (_putenv_s("TMP", root.string().c_str()) != 0 || _putenv_s("TEMP", root.string().c_str()) != 0) return 1;
#else
    if (setenv("TMPDIR", root.c_str(), 1) != 0) return 1;
#endif
    const auto legacy = root / "arc-slang-1";
    const auto occupied = root / ("arc-slang-" + std::to_string(process) + "-1");
    for (const auto& directory : {legacy, occupied})
    {
        std::filesystem::create_directory(directory);
        std::ofstream(directory / "owner.txt") << "another compiler";
    }
    for (unsigned attempt = 0; attempt < 3; ++attempt)
    {
        const arc::render::tools::slang_shader_compiler compiler({.executable = executable});
        if (!compiler.available())
        {
            std::cerr << "Fake compiler version probe failed\n";
            return 1;
        }
        for (const auto& directory : {legacy, occupied})
        {
            std::ifstream input(directory / "owner.txt");
            std::string owner;
            std::getline(input, owner);
            if (owner != "another compiler")
            {
                std::cerr << "Compiler consumed another process's temporary directory\n";
                return 1;
            }
        }
        if (std::distance(std::filesystem::directory_iterator(root), std::filesystem::directory_iterator{}) != 2)
        {
            std::cerr << "Compiler did not clean up its own temporary directory\n";
            return 1;
        }
    }
    return 0;
}
