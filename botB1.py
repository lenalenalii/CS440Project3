import math
from Map_Generation import Ship
from pathfinder import Pathfinder
import random


def getEuclideanDistance(point1, point2):
    return ((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2) ** 0.5


def getPingProb(PointA, PointB, a):
    return pow(math.e, -a * (getEuclideanDistance(PointA, PointB) - 1))

# the actual detector. this is the ONLY place the real lostbot location gets used.
# rolls a random number: if it lands under the ping chance we get a ping (1), otherwise no ping (0)
def run_detector(LocBot, LostBot, a):
    ping_prob = getPingProb(LocBot, LostBot, a)
    if random.random() < ping_prob:
        return 1
    else:
        return 0


def update_probMatrix(LocBot, probMatrix, open_squares, outcome, alpha):
    for (r, c) in open_squares:
        if (r, c) == LocBot:
            probMatrix[r][c] = 0
            continue
        p = getPingProb(LocBot, (r, c), alpha)
        probMatrix[r][c] *= p if outcome == 1 else (1 - p)
    total = sum(probMatrix[r][c] for (r, c) in open_squares)
    for (r, c) in open_squares:
        probMatrix[r][c] /= total

# picks the cell to walk to by highest probability, then closest to the bot, then random
def find_max_prob(probMatrix, open_squares, LocBot):
    best_prob = max(probMatrix[r][c] for (r, c) in open_squares)

    tied = [(r, c) for (r, c) in open_squares if probMatrix[r][c] == best_prob]

    closest_dist = min(getEuclideanDistance(LocBot, cell) for cell in tied)

    closest = [cell for cell in tied if getEuclideanDistance(LocBot, cell) == closest_dist]

    return random.choice(closest)

# verbose helper, prints the prob matrix as percentages
def print_probMatrix(probMatrix, open_squares, LocBot, LostBot):
    open_set = set(open_squares)
    for r in range(len(probMatrix)):
        row = []
        for c in range(len(probMatrix)):
            if (r, c) == LocBot:
                row.append("  R  ")
            elif (r, c) not in open_set:
                row.append("  #  ")
            else:
                mark = "*" if (r, c) == LostBot else " "
                row.append(f"{probMatrix[r][c] * 100:4.1f}{mark}")
        print("".join(row))
    print("sum =", round(sum(probMatrix[r][c] for (r, c) in open_squares) * 100, 2), "%")
    print()



def run_botB1(ship, LocBot, LostBot, alpha, pathfinder, scanCost = 0.5, travelCost = 1.0, verbose = False, recorder = None):
    outcome = -1
    distance_traveled = 0
    scans = 0
    total_cost = 0.0

    if verbose:
        ship.print_matrix(LocBot, LostBot)

    #initialization. Creates prob matrix, sets all open spots to 1, and sets current locbot position to 0
    prob_matrix = [[0 for _ in range(ship.D)] for _ in range(ship.D)]
    open_squares = ship.get_open_squares()
    for square in open_squares:
        prob_matrix[square[0]][square[1]] = 1

    prob_matrix[LocBot[0]][LocBot[1]] = 0

    while True:
        if verbose:
            ship.print_matrix(LocBot, LostBot)

        ping_outcome = run_detector(LocBot, LostBot, alpha)
        scans += 1
        total_cost += scanCost

        # check if we've found lost bot
        if LocBot == LostBot:
            if verbose:
                print("BOT FOUND LOST BOT!")
            outcome = 0 # found lost bot
            break
        else:
            prob_matrix[LocBot[0]][LocBot[1]] = 0


        if verbose:
            if ping_outcome == 1:
                print("Got Ping!")
            else:
                print("No Ping!")
        update_probMatrix(LocBot, prob_matrix, open_squares, ping_outcome, alpha)
        if recorder: recorder.record(LocBot, prob_matrix, distance_traveled)

        target = find_max_prob(prob_matrix, open_squares, LocBot)

        if verbose:
            print_probMatrix(prob_matrix, open_squares, LocBot, LostBot)
            print("Target:", target)

        path = pathfinder.find_path(ship, LocBot, target)

        if not path:
            print("No path found ??? Terminating")
            break

        for step in path[1:]:
            LocBot = step
            distance_traveled += travelCost
            total_cost += travelCost
            if recorder and step != path[-1]:
                recorder.record(LocBot, prob_matrix, distance_traveled)
            # if LocBot == LostBot:
            #     if verbose:
            #         print("BOT FOUND LOST BOT!")
            #     outcome = 0 # found lost bot
            #     break
            # prob_matrix[LocBot[0]][LocBot[1]] = 0
            if verbose:
                print("BOT MOVED TO", LocBot)


    if LocBot == LostBot:
        outcome = 0
    else:
        outcome = 1 # did not find lost bot ???
    return outcome, distance_traveled, scans, 0, total_cost, 0


if __name__ == "__main__":
    ship = Ship(10)
    pathfinder = Pathfinder()

    LocBot = ship.get_random_open_cell()
    LostBot = ship.get_random_open_cell(exclude={LocBot})

    print("LocBot start:", LocBot)
    print("LostBot start:", LostBot)
    print()

    result = run_botB1(ship, LocBot, LostBot, 0.5, pathfinder, verbose=True)
    print("Result: ", result)