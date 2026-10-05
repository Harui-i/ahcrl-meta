#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <deque>
#include <iostream>
#include <stdexcept>
#include <queue>
#include <string>
#include <vector>

// Build: g++ -std=c++20 -O2 -Wall -Wextra -Wpedantic rulebase2.cpp -o rulebase2
// Run:   ./rulebase2 < ../tools/in/0000.txt > /tmp/rulebase2.out
// Insert slimes into a fixed schedule, nearest to their nests first. Existing
// jumps cost zero; a new jump costs one. Towers are stored bottom to top.
class Solver {
    static constexpr int HEIGHT = 8;
    static constexpr int MARKER = -2;
    static constexpr std::array<char, 4> DIR = {'U', 'D', 'L', 'R'};
    static constexpr std::array<int, 4> DR = {-1, 1, 0, 0};
    static constexpr std::array<int, 4> DC = {0, 0, -1, 1};
    using Tower = std::vector<int>;

    struct Operation {
        int source, target, retained, direction, length;
    };
    struct Slime {
        int cell, color, distance;
    };
    // The tower is unchanged at every time in [begin, end]. If end < T,
    // operation end touches this cell, and its next interval starts at end+1.
    struct Interval {
        int cell, begin, end;
        Tower tower;
    };
    struct Label {
        int interval, z, time, cost, parent;
        // A new operation is inserted before operation time of the parent
        // transition. A zero-cost transition can instead change a base cut.
        int event, retained;
        bool added, alive = true;
        Operation operation;
    };
    struct Timeline {
        std::vector<Interval> intervals;
        std::vector<std::vector<int>> by_cell;
    };

    int n = 0, colors = 0;
    std::vector<std::string> board;
    std::vector<int> nests, nest_color, initial;
    std::vector<bool> inserted;
    // rays[cell][direction] lists consecutive floor cells; walls stop rays.
    std::vector<std::array<std::vector<int>, 4>> rays;
    std::vector<Operation> schedule;
    std::chrono::steady_clock::time_point started;

    void absorb(Tower &tower, int cell, int color = -1) const {
        while (!tower.empty() &&
               (tower.back() == MARKER ? color : tower.back()) == nest_color[cell]) {
            tower.pop_back();
        }
    }

    void apply(std::vector<Tower> &towers, const Operation &op) const {
        Tower &from = towers[op.source];
        Tower &to = towers[op.target];
        assert(op.retained >= 0 && op.retained < static_cast<int>(from.size()));
        assert(op.length > 0 && op.length <= op.retained + 1);
        assert(op.length <= static_cast<int>(rays[op.source][op.direction].size()));
        assert(rays[op.source][op.direction][op.length - 1] == op.target);
        assert(to.size() + from.size() - op.retained <= HEIGHT);
        for (int i = static_cast<int>(from.size()) - 1; i >= op.retained; --i) {
            to.push_back(from[i]);
        }
        from.resize(op.retained);
        absorb(from, op.source);
        absorb(to, op.target);
    }

    std::vector<Tower> initial_towers() const {
        std::vector<Tower> towers(n * n);
        for (int cell = 0; cell < n * n; ++cell) {
            if (inserted[cell]) {
                towers[cell].push_back(initial[cell]);
            }
        }
        return towers;
    }

    Timeline make_timeline() const {
        Timeline result;
        result.by_cell.resize(n * n);
        auto towers = initial_towers();
        const int end = static_cast<int>(schedule.size());
        for (int cell = 0; cell < n * n; ++cell) {
            result.by_cell[cell].push_back(static_cast<int>(result.intervals.size()));
            result.intervals.push_back({cell, 0, end, towers[cell]});
        }
        for (int t = 0; t < end; ++t) {
            const auto &op = schedule[t];
            apply(towers, op);
            for (int cell : {op.source, op.target}) {
                result.intervals[result.by_cell[cell].back()].end = t;
                result.by_cell[cell].push_back(static_cast<int>(result.intervals.size()));
                result.intervals.push_back({cell, t + 1, end, towers[cell]});
            }
        }
        for (const auto &tower : towers) {
            assert(tower.empty());
        }
        return result;
    }

    static int interval_at(const Timeline &timeline, int cell, int t) {
        const auto &ids = timeline.by_cell[cell];
        const auto it = std::upper_bound(ids.begin(), ids.end(), t, [&](int time, int id) {
            return time < timeline.intervals[id].begin;
        });
        assert(it != ids.begin());
        return *std::prev(it);
    }

    // x occupies a slot with z other slimes below it. All slots inside a
    // contiguous run of x's color represent the same physical tower. Keep
    // its uppermost slot, but allow either side of a cut through that run.
    static int normalize(const Tower &tower, int z, int color) {
        while (z < static_cast<int>(tower.size()) && tower[z] == color) {
            ++z;
        }
        return z;
    }

    // Check a scheduled jump with x inserted. Comparing both resulting towers
    // after removing x prevents x from blocking (or advancing) anybody else's
    // absorption. Capacity is checked BEFORE absorption, as in the official rules.
    bool follow_event(const Timeline &timeline, const Label &label, int color,
                      int slot, bool stays, int &next_cell, int &next_z,
                      int &retained) const {
        const auto &interval = timeline.intervals[label.interval];
        const int t = interval.end;
        const auto &op = schedule[t];
        Tower from = timeline.intervals[interval_at(timeline, op.source, t)].tower;
        Tower to = timeline.intervals[interval_at(timeline, op.target, t)].tower;
        if (interval.cell == op.source) {
            from.insert(from.begin() + slot, MARKER);
        } else {
            assert(interval.cell == op.target);
            to.insert(to.begin() + slot, MARKER);
        }
        retained = op.retained + (interval.cell == op.source && stays ? 1 : 0);
        if (to.size() + from.size() - retained > HEIGHT) {
            return false;
        }
        for (int i = static_cast<int>(from.size()) - 1; i >= retained; --i) {
            to.push_back(from[i]);
        }
        from.resize(retained);
        absorb(from, op.source, color);
        absorb(to, op.target, color);
        next_cell = -1;
        next_z = 0;
        for (int cell : {op.source, op.target}) {
            Tower &tower = cell == op.source ? from : to;
            const auto marker = std::find(tower.begin(), tower.end(), MARKER);
            if (marker != tower.end()) {
                next_cell = cell;
                next_z = static_cast<int>(marker - tower.begin());
                tower.erase(marker);
            }
            const auto &expected = timeline.intervals[interval_at(timeline, cell, t + 1)].tower;
            if (tower != expected) {
                return false;
            }
        }
        return true;
    }

    std::vector<Operation> insert_shortest(const Slime &slime) const {
        const Timeline timeline = make_timeline();
        std::vector<Label> labels;
        // Keep Pareto labels: a later arrival with fewer added jumps need not
        // dominate an earlier arrival that can catch an earlier free ride.
        std::vector<std::array<std::vector<int>, HEIGHT>> frontier(timeline.intervals.size());
        std::deque<int> queue;
        auto enqueue = [&](Label label) {
            if (label.interval >= 0) {
                const auto &tower = timeline.intervals[label.interval].tower;
                if (tower.size() >= HEIGHT) {
                    return;
                }
                label.z = normalize(tower, label.z, slime.color);
                auto &bucket = frontier[label.interval][label.z];
                for (int id : bucket) {
                    const auto &old = labels[id];
                    if (old.alive && old.cost <= label.cost && old.time <= label.time) {
                        return;
                    }
                }
                for (int id : bucket) {
                    auto &old = labels[id];
                    if (old.cost >= label.cost && old.time >= label.time) {
                        old.alive = false;
                    }
                }
                bucket.push_back(static_cast<int>(labels.size()));
            }
            const int id = static_cast<int>(labels.size());
            const bool zero = label.parent >= 0 && label.cost == labels[label.parent].cost;
            labels.push_back(label);
            if (zero) {
                queue.push_front(id);
            } else {
                queue.push_back(id);
            }
        };
        enqueue({interval_at(timeline, slime.cell, 0), 0, 0, 0, -1,
                 -1, -1, false, true, {0, 0, 0, 0, 0}});
        int goal = -1;
        while (!queue.empty()) {
            const int id = queue.front();
            queue.pop_front();
            // Copy: enqueue may reallocate labels.
            const Label current = labels[id];
            if (!current.alive) {
                continue;
            }
            if (current.interval < 0) {
                goal = id;
                break;
            }
            const auto &interval = timeline.intervals[current.interval];
            const int cell = interval.cell;
            const int h = static_cast<int>(interval.tower.size());
            int low = current.z;
            while (low > 0 && interval.tower[low - 1] == slime.color) {
                --low;
            }
            if (interval.end < static_cast<int>(schedule.size())) {
                const auto &op = schedule[interval.end];
                auto follow = [&](int slot, bool stays) {
                    int next_cell = -1, next_z = 0, retained = 0;
                    if (!follow_event(timeline, current, slime.color, slot, stays,
                                      next_cell, next_z, retained)) {
                        return;
                    }
                    const int next = next_cell < 0 ? -1 :
                                     interval_at(timeline, next_cell, interval.end + 1);
                    enqueue({next, next_z, interval.end + 1, current.cost, id,
                             interval.end, retained, false, true, op});
                };
                if (cell == op.target) {
                    follow(current.z, false);
                } else {
                    if (low <= op.retained) {
                        follow(low, true);
                    }
                    if (current.z >= op.retained) {
                        follow(current.z, false);
                    }
                }
            }
            if (current.z != h) {
                continue;
            }
            // x can be exchanged with the top same-color slime and jump alone.
            // Its h supporting slimes allow lengths 1..h+1. Only try "now"
            // and times immediately after a destination tower changes.
            for (int d = 0; d < 4; ++d) {
                const int max_length = std::min(h + 1, static_cast<int>(rays[cell][d].size()));
                for (int length = 1; length <= max_length; ++length) {
                    const int target = rays[cell][d][length - 1];
                    const auto &ids = timeline.by_cell[target];
                    const int first = interval_at(timeline, target, current.time);
                    auto it = std::lower_bound(ids.begin(), ids.end(), first, [&](int a, int b) {
                        return timeline.intervals[a].begin < timeline.intervals[b].begin;
                    });
                    for (; it != ids.end(); ++it) {
                        const auto &destination = timeline.intervals[*it];
                        const int t = std::max(current.time, destination.begin);
                        if (t > interval.end) {
                            break;
                        }
                        if (destination.tower.size() >= HEIGHT) {
                            continue;
                        }
                        const bool home = nest_color[target] == slime.color;
                        enqueue({home ? -1 : *it,
                                 static_cast<int>(destination.tower.size()), t,
                                 current.cost + 1, id, t, h, true, true,
                                 {cell, target, h, d, length}});
                    }
                }
            }
        }
        if (goal < 0) {
            throw std::runtime_error("Insertion path not found for cell " +
                                     std::to_string(slime.cell));
        }
        std::vector<int> path;
        for (int id = goal; labels[id].parent >= 0; id = labels[id].parent) {
            path.push_back(id);
        }
        std::reverse(path.begin(), path.end());
        std::vector<std::vector<Operation>> before(schedule.size() + 1);
        auto updated = schedule;
        for (int id : path) {
            const auto &label = labels[id];
            if (label.added) {
                before[label.event].push_back(label.operation);
            } else {
                updated[label.event].retained = label.retained;
            }
        }
        std::vector<Operation> result;
        result.reserve(schedule.size() + labels[goal].cost);
        for (int t = 0; t <= static_cast<int>(schedule.size()); ++t) {
            result.insert(result.end(), before[t].begin(), before[t].end());
            if (t < static_cast<int>(schedule.size())) {
                result.push_back(updated[t]);
            }
        }
        return result;
    }

public:
    void run() {
        started = std::chrono::steady_clock::now();
        if (!(std::cin >> n >> colors)) {
            return;
        }
        board.resize(n);
        nests.resize(colors);
        nest_color.assign(n * n, -1);
        initial.assign(n * n, -1);
        inserted.assign(n * n, false);
        rays.resize(n * n);
        std::vector<int> population(colors, 0);
        for (int r = 0; r < n; ++r) {
            std::cin >> board[r];
            for (int c = 0; c < n; ++c) {
                const int cell = r * n + c;
                const char ch = board[r][c];
                if ('a' <= ch && ch <= 'l') {
                    initial[cell] = ch - 'a';
                    ++population[ch - 'a'];
                } else if ('A' <= ch && ch <= 'L') {
                    nests[ch - 'A'] = cell;
                    nest_color[cell] = ch - 'A';
                }
            }
        }
        for (int cell = 0; cell < n * n; ++cell) {
            if (board[cell / n][cell % n] == '#') {
                continue;
            }
            for (int d = 0; d < 4; ++d) {
                for (int length = 1; length <= HEIGHT; ++length) {
                    const int r = cell / n + DR[d] * length;
                    const int c = cell % n + DC[d] * length;
                    if (r < 0 || r >= n || c < 0 || c >= n || board[r][c] == '#') {
                        break;
                    }
                    rays[cell][d].push_back(r * n + c);
                }
            }
        }
        std::vector<std::vector<int>> distance(colors, std::vector<int>(n * n, -1));
        for (int color = 0; color < colors; ++color) {
            std::queue<int> queue;
            distance[color][nests[color]] = 0;
            queue.push(nests[color]);
            while (!queue.empty()) {
                const int cell = queue.front();
                queue.pop();
                for (int d = 0; d < 4; ++d) {
                    if (rays[cell][d].empty()) {
                        continue;
                    }
                    const int next = rays[cell][d][0];
                    if (distance[color][next] < 0) {
                        distance[color][next] = distance[color][cell] + 1;
                        queue.push(next);
                    }
                }
            }
        }
        std::vector<Slime> order;
        for (int cell = 0; cell < n * n; ++cell) {
            if (initial[cell] >= 0) {
                order.push_back({cell, initial[cell], distance[initial[cell]][cell]});
            }
        }
        std::stable_sort(order.begin(), order.end(), [&](const Slime &a, const Slime &b) {
            if (a.distance != b.distance) {
                return a.distance < b.distance;
            }
            // Deliver rarer colors first on ties, leaving more supports in place.
            return population[a.color] < population[b.color];
        });
        for (const auto &slime : order) {
            schedule = insert_shortest(slime);
            inserted[slime.cell] = true;
        }
        auto towers = initial_towers();
        for (const auto &op : schedule) {
            apply(towers, op);
        }
        for (const auto &tower : towers) {
            assert(tower.empty());
        }
        if (schedule.size() > 100000) {
            throw std::runtime_error("Schedule exceeds the operation limit");
        }
        const std::size_t count = schedule.size();
        for (std::size_t i = 0; i < count; ++i) {
            const auto &op = schedule[i];
            std::cout << op.source / n << ' ' << op.source % n << ' '
                      << op.retained << ' ' << DIR[op.direction] << ' ' << op.length << '\n';
        }
        std::cerr << "operations=" << count << " slimes=" << order.size()
                  << " elapsed_ms="
                  << std::chrono::duration_cast<std::chrono::milliseconds>(
                         std::chrono::steady_clock::now() - started).count()
                  << '\n';
    }
};

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    Solver solver;
    solver.run();
}
