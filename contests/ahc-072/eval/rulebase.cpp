#include <algorithm>
#include <array>
#include <cassert>
#include <functional>
#include <iostream>
#include <numeric>
#include <queue>
#include <string>
#include <vector>

// Build: g++ -std=c++20 -O2 -Wall -Wextra -Wpedantic rulebase.cpp -o rulebase
// Run:   ./rulebase < ../tools/in/0000.txt > /tmp/rulebase.out
// Towers are stored bottom to top, with zero-based color IDs.
class Solver {
    static constexpr int BATCH_SIZE = 7;
    static constexpr std::array<char, 4> DIRECTIONS = {'U', 'D', 'L', 'R'};
    static constexpr std::array<int, 4> DR = {-1, 1, 0, 0};
    static constexpr std::array<int, 4> DC = {0, 0, -1, 1};

    int n = 0;
    int colors = 0;
    int operations = 0;
    std::vector<std::string> board;
    std::vector<int> nests;
    std::vector<int> nest_color;
    std::vector<std::vector<int>> stacks;
    std::vector<std::vector<int>> neighbors;

    void absorb(int cell) {
        auto &stack = stacks[cell];
        while (!stack.empty() && stack.back() == nest_color[cell]) {
            stack.pop_back();
        }
    }

    // Move only the carried group. At most one resident slime stays behind.
    // Seven passengers plus that resident always fit the height limit of eight.
    void move(int source, int target, int carried) {
        auto &from = stacks[source];
        auto &to = stacks[target];
        const int retained = static_cast<int>(from.size()) - carried;
        assert(carried > 0 && retained >= 0);
        assert(static_cast<int>(to.size()) + carried <= 8);
        assert(operations < 100000);

        int direction = -1;
        for (int d = 0; d < 4; ++d) {
            if (source / n + DR[d] == target / n &&
                source % n + DC[d] == target % n) {
                direction = d;
                break;
            }
        }
        assert(direction >= 0);
        std::cout << source / n << ' ' << source % n << ' ' << retained << ' '
                  << DIRECTIONS[direction] << " 1\n";
        ++operations;

        // A somersault reverses the jumping suffix.
        for (int i = static_cast<int>(from.size()) - 1; i >= retained; --i) {
            to.push_back(from[i]);
        }
        from.resize(retained);
        absorb(source);
        absorb(target);
    }

    void return_color(int color) {
        const int root = nests[color];
        const int cells = n * n;
        std::vector<int> parent(cells, -1);
        std::vector<int> order;
        std::vector<std::vector<int>> children(cells);
        std::queue<int> queue;
        parent[root] = root;
        queue.push(root);
        while (!queue.empty()) {
            const int cell = queue.front();
            queue.pop();
            order.push_back(cell);
            for (int next : neighbors[cell]) {
                if (parent[next] < 0) {
                    parent[next] = cell;
                    children[cell].push_back(next);
                    queue.push(next);
                }
            }
        }

        // Before and after processing a color, every tower is a singleton.
        // Prune branches without this color, and collect fuller branches first.
        std::vector<int> count(cells, 0);
        for (int cell : order) {
            assert(stacks[cell].size() <= 1);
            count[cell] = !stacks[cell].empty() && stacks[cell].back() == color;
        }
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            if (*it != root) {
                count[parent[*it]] += count[*it];
            }
        }
        std::vector<int> tour{root};
        std::function<void(int)> visit = [&](int cell) {
            auto &branches = children[cell];
            std::stable_sort(branches.begin(), branches.end(), [&](int a, int b) {
                return count[a] > count[b];
            });
            for (int child : branches) {
                if (count[child] == 0) {
                    continue;
                }
                tour.push_back(child);
                visit(child);
                tour.push_back(cell);
            }
        };
        visit(root);

        int cursor = root;
        int carried = 0;
        for (std::size_t i = 1; i < tour.size(); ++i) {
            const int next = tour[i];
            if (carried > 0) {
                move(cursor, next, carried);
            }
            // With no passengers, the cursor is virtual: no operation is needed.
            cursor = next;
            if (cursor == root) {
                carried = 0;
            } else if (!stacks[cursor].empty() && stacks[cursor].front() == color) {
                carried = static_cast<int>(stacks[cursor].size());
            }

            if (carried == BATCH_SIZE) {
                const int resume = cursor;
                // Keep the payload fixed during delivery. Any same-color resident
                // encountered en route is left behind for the planned traversal.
                while (cursor != root) {
                    const int target = parent[cursor];
                    move(cursor, target, carried);
                    cursor = target;
                }
                carried = 0;
                cursor = resume;
            }
        }
        assert(carried == 0);
        for (const auto &stack : stacks) {
            assert(stack.size() <= 1);
            assert(stack.empty() || stack.back() != color);
        }
    }

public:
    void run() {
        if (!(std::cin >> n >> colors)) {
            return;
        }
        board.resize(n);
        nests.resize(colors);
        nest_color.assign(n * n, -1);
        stacks.resize(n * n);
        neighbors.resize(n * n);
        std::vector<int> population(colors, 0);
        for (int r = 0; r < n; ++r) {
            std::cin >> board[r];
            for (int c = 0; c < n; ++c) {
                const int cell = r * n + c;
                const char ch = board[r][c];
                if ('a' <= ch && ch <= 'l') {
                    stacks[cell].push_back(ch - 'a');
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
                const int r = cell / n + DR[d];
                const int c = cell % n + DC[d];
                if (0 <= r && r < n && 0 <= c && c < n && board[r][c] != '#') {
                    neighbors[cell].push_back(r * n + c);
                }
            }
        }
        std::vector<int> color_order(colors);
        std::iota(color_order.begin(), color_order.end(), 0);
        std::stable_sort(color_order.begin(), color_order.end(), [&](int a, int b) {
            return population[a] > population[b];
        });
        for (int color : color_order) {
            return_color(color);
        }
        for (const auto &stack : stacks) {
            assert(stack.empty());
        }
        // For F floor cells and M initial slimes, tours use at most 2K(F-1)
        // moves and full-batch deliveries at most floor(M/7)(F-1) moves.
        // F <= 400, K <= 12, M <= 396 imply T <= 31,920 < 100,000.
    }
};

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    Solver solver;
    solver.run();
}
