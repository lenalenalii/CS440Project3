import random

class Ship:
    # ship matrix
    D = None

    def _return_valid_random_coordinate(self): # Identify all currently blocked cells that have exactly one open neighbor.
        offsets = [(-1,0), (1,0), (0,-1), (0,1)]
        valid = []

        for r in range(self.D):
            for c in range (self.D):
                if self.ship[r][c] == 0:
                    open_count = 0
                    for dx, dy in offsets:
                        nr, nc = r + dx, c + dy
                        if 0 <= nr < self.D and 0 <= nc < self.D:
                            if self.ship[nr][nc] == 1:
                                open_count += 1

                    if open_count == 1:
                        valid.append((r,c))

        if len(valid) == 0:
            return None

        return random.choice(valid)


    def _get_deadends(self):
        offsets = [(-1,0), (1,0), (0,-1), (0,1)]
        deadends = []


        for r in range(self.D):
            for c in range (self.D):
                if self.ship[r][c] == 1:
                    neighbor_count = 0
                    for dx, dy in offsets:
                        nr, nc = r + dx, c + dy
                        if 0 <= nr < self.D and 0 <= nc < self.D:
                            if self.ship[nr][nc] == 1:
                                neighbor_count += 1
                    if neighbor_count == 1:
                        deadends.append((r,c))

        return deadends


    def _open_neighbor(self, deadend):
        offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        valid = []
        x, y = deadend

        for dx, dy in offsets:
            nr, nc = x + dx, y + dy
            if 0 <= nr < self.D and 0 <= nc < self.D:
                if self.ship[nr][nc] == 0:
                    valid.append((nr, nc))


        c1, c2 = random.choice(valid)
        self.ship[c1][c2] = 1


    def _half_deadends(self):
        current = len(self._get_deadends())

        if current <= 1: #if none, return
            return

        target_deadend_count = max(0, current // 2)

        while len(self._get_deadends()) > target_deadend_count:
            deadend = random.choice(self._get_deadends())
            self._open_neighbor(deadend)

        return

    def _create_initial_ship(self):
            for _ in range(self.D):
                row = []
                for _ in range(self.D):
                    row.append(0)
                self.ship.append(row)
    
            self.ship[random.randint(1,self.D-2)][random.randint(1,self.D-2)] = 1 # open initial spot
    
    def _main_ship_gen(self):
        coord = self._return_valid_random_coordinate() 
        while coord is not None:
            x,y = coord
            self.ship[x][y] = 1
            coord = self._return_valid_random_coordinate()

    def print_matrix(self, bot=None, button=None): #helper to visualize ship
        for r in range(self.D):
            row = []
            for c in range(self.D):
                if (r, c) == bot:
                    row.append("R")
                elif (r, c) == button:
                    row.append("L")
                else:
                    row.append(str(self.ship[r][c]))
            print(" ".join(row))
        print()

    def get_ship(self):
        return self.ship

    def get_random_open_cell(self, exclude=()):
        while True:
            x, y = random.randrange(self.D), random.randrange(self.D)
            if self.ship[x][y] == 1 and (x, y) not in exclude:
                return x, y

    def place(self, entity):
        x, y = self.get_random_open_cell()
        self.ship[x][y] = entity
        return x, y

    def get_all_neighbors(self, x, y):
        offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        neighbors = []

        for offset in offsets:
            dx, dy = offset
            nr, nc = x + dx, y + dy
            if 0 <= nr < self.D and 0 <= nc < self.D:
                if self.ship[nr][nc] == 1:
                    neighbors.append((nr, nc))

        return neighbors

    def move_bot(self, old_pos, new_pos):
        old_x, old_y = old_pos
        new_x, new_y = new_pos

        self.ship[new_x][new_y] = "R"
        self.ship[old_x][old_y] = 1

    def get_open_squares(self):
        open_squares = set()
        for r in range(self.D):
            for c in range(self.D):
                if self.ship[r][c] == 1:
                    open_squares.add((r,c))
        return open_squares

    def __init__(self, D: int):
        if D < 3:
            raise ValueError("D must be >= 3 (ship needs an interior cells)")
        self.ship = []
        self.D = D # set global dimension var
        self._create_initial_ship() # create initial seed ship
        self._main_ship_gen() # Main ship generation by iterative opening of valid cells
        self._half_deadends() #half deadends
        if sum(row.count(1) for row in self.ship) < 3:  # need bot, fire, button
            raise ValueError("Ship too small; regenerate or increase D")
        
