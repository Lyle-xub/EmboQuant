#pragma once

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <limits>
#include <tuple>
#include <type_traits>

namespace qmq {

template<class T> T unbox(PyObject* object) {
    if constexpr (std::is_pointer_v<T>) {
        return object == Py_None ? nullptr : reinterpret_cast<T>(PyLong_AsVoidPtr(object));
    } else if constexpr (std::is_same_v<T, bool>) {
        const int value = PyObject_IsTrue(object);
        return value > 0;
    } else if constexpr (std::is_floating_point_v<T>) {
        return static_cast<T>(PyFloat_AsDouble(object));
    } else if constexpr (std::is_unsigned_v<T>) {
        return static_cast<T>(PyLong_AsUnsignedLongLong(object));
    } else {
        const long long value = PyLong_AsLongLong(object);
        if (!PyErr_Occurred() && (value < std::numeric_limits<T>::min() || value > std::numeric_limits<T>::max()))
            PyErr_SetString(PyExc_OverflowError, "QMQ native integer argument is out of range");
        return static_cast<T>(value);
    }
}

template<auto Function> struct Call;

template<class Ret, class... Args, Ret (*Function)(Args...)>
struct Call<Function> {
    template<std::size_t... Index>
    static PyObject* invoke(PyObject* args, std::index_sequence<Index...>) {
        const std::tuple<Args...> native{unbox<Args>(PyTuple_GET_ITEM(args, Index))...};
        if (PyErr_Occurred()) return nullptr;
        if constexpr (std::is_void_v<Ret>) {
            std::apply(Function, native);
            Py_RETURN_NONE;
        } else {
            Ret value;
            Py_BEGIN_ALLOW_THREADS
            value = std::apply(Function, native);
            Py_END_ALLOW_THREADS
            if constexpr (std::is_same_v<Ret, bool>) return PyBool_FromLong(value);
            else if constexpr (std::is_pointer_v<Ret>) return PyLong_FromVoidPtr(value);
            else if constexpr (std::is_unsigned_v<Ret>) return PyLong_FromUnsignedLongLong(value);
            else return PyLong_FromLongLong(value);
        }
    }

    static PyObject* python(PyObject*, PyObject* args) {
        if (PyTuple_GET_SIZE(args) != sizeof...(Args)) {
            PyErr_Format(PyExc_TypeError, "QMQ native operation expects %zu arguments", sizeof...(Args));
            return nullptr;
        }
        return invoke(args, std::index_sequence_for<Args...>{});
    }
};

}  // namespace qmq

#define QMQ_ENTRY(name, function) {name, qmq::Call<&function>::python, METH_VARARGS, nullptr}
