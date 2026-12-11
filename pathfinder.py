import heapq

class Pathfinder:
    def get_manhattan(self, a, b, x, y):
        return abs(a - x) + abs(y - b)

    def find_path(self, ship, start, goal, blocked = None):
        if blocked is None:
            blocked = set()

        fringe = []
        costs = {start: 0}  # g(n)
        prev = {}

        heapq.heappush(fringe, (0, (start)))

        while fringe:
            curr_cost, curr_node = heapq.heappop(fringe)

            if curr_node == goal:
                break

            currX, currY = curr_node

            neighbors = ship.get_all_neighbors(currX, currY)
            for n in neighbors:
                if n in blocked:
                    continue
                tentative_cost = costs[(currX, currY)] + 1
                if n not in costs or tentative_cost < costs[n]:
                    costs[n] = tentative_cost
                    prev[n] = curr_node

                    nX, nY = n

                    f_cost = tentative_cost + self.get_manhattan(nX,nY,goal[0],goal[1])
                    heapq.heappush(fringe, (f_cost, n))

        if goal not in costs:
            return None

        ptr = goal
        path = []
        while ptr != start:
            path.append(ptr)
            ptr = prev[ptr]
        path.append(ptr)
        path.reverse()
        return path