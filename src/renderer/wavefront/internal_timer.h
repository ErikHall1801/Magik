#pragma once

#include <chrono>

namespace magik
{
    template<typename T_function, typename... function_args> static float timer_measure_durration(T_function&& f, function_args&&... f_args)
    {
        auto t0 = std::chrono::steady_clock::now();
        std::forward<T_function>(f)(std::forward<function_args>(f_args)...);
        auto t1 = std::chrono::steady_clock::now();
        auto e = t1-t0;
        return std::chrono::duration_cast<std::chrono::duration<float, std::milli>>(e).count();
    }

    static auto timer_start()
    {
        return std::chrono::steady_clock::now();
    }

    static float timer_stop(std::chrono::steady_clock::time_point t0)
    {
        auto t1 = std::chrono::steady_clock::now();
        auto e = t1-t0;
        return std::chrono::duration_cast<std::chrono::duration<float, std::milli>>(e).count();
    }
}
