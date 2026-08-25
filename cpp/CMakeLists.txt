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

install(TARGETS _wvs_core DESTINATION wvs_ppo/native)
