#pragma once

#include <chrono>

using Clock = std::chrono::steady_clock;

inline auto seconds_start() {
	const auto start = Clock::now();
	return start;
}

inline double seconds_since(std::chrono::steady_clock::time_point start) {
	const std::chrono::duration<double> elapsed = Clock::now() - start;
	return elapsed.count();
}