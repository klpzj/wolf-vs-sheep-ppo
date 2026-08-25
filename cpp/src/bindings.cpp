#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "wvs_core/batched_env.hpp"

namespace py = pybind11;

namespace {

py::dict backend_info() {
    py::dict info;
    info["backend"] = "cpp";
    info["version"] = "0.1.0";
    info["simd"] = "none";
    info["threading"] = "native";
    return info;
}

}  // namespace

PYBIND11_MODULE(_wvs_core, module) {
    module.doc() = "Native C++ backend skeleton for wolf-vs-sheep environments.";
    module.def("backend_info", &backend_info, "Return native backend diagnostic information.");

    py::class_<wvs_core::BatchedWolfSheepEnv>(module, "BatchedWolfSheepEnv")
        .def(
            py::init<int, py::dict, py::dict, py::dict, std::uint64_t, bool, int>(),
            py::arg("num_envs"),
            py::arg("env_config"),
            py::arg("obs_config"),
            py::arg("reward_config"),
            py::arg("seed"),
            py::arg("auto_reset") = true,
            py::arg("thread_count") = 1
        )
        .def("reset", &wvs_core::BatchedWolfSheepEnv::reset, py::arg("seed") = py::none())
        .def("step", &wvs_core::BatchedWolfSheepEnv::step, py::arg("actions"))
        .def("stats", &wvs_core::BatchedWolfSheepEnv::stats)
        .def("render_state", &wvs_core::BatchedWolfSheepEnv::render_state, py::arg("env_index"))
        .def("config", &wvs_core::BatchedWolfSheepEnv::config)
        .def("set_state", &wvs_core::BatchedWolfSheepEnv::set_state, py::arg("env_index"), py::arg("state"))
        .def("get_state", &wvs_core::BatchedWolfSheepEnv::get_state, py::arg("env_index"));
}
