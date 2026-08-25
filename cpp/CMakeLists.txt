set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)
find_package(Threads REQUIRED)

pybind11_add_module(_wvs_core
  src/bindings.cpp
  src/batched_env.cpp
)

target_compile_features(_wvs_core PRIVATE cxx_std_17)
target_include_directories(_wvs_core PRIVATE include)
target_link_libraries(_wvs_core PRIVATE Threads::Threads)

# The extension only links system libraries. Build-environment paths make
# binary wheels non-portable, especially when built inside Conda.
set_target_properties(_wvs_core PROPERTIES
  SKIP_BUILD_RPATH TRUE
  INSTALL_RPATH ""
  INSTALL_RPATH_USE_LINK_PATH FALSE
)

install(TARGETS _wvs_core DESTINATION wvs_ppo/native)
