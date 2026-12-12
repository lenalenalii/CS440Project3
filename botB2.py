import math
from Map_Generation import Ship
from pathfinder import Pathfinder
import random


# Overall Goal: Reduce Expected Cost. We take the top two highest probability candidates and use an expected cost calculation to
# find which going to first would overall reduce our cost. i.e. is it better to go to A and then B or B and then A. We want to ping at
# the first destination we choose since it is cheap (0.5 vs 1 per move) and the result updates the whole prob matrix. That means we
# don't have to commit to going to the second one. So we only use the second candidate to decide which one to visit first, then
# re-plan from scratch after the ping with the new probabilities.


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


def beats(new_prob, new_dist, current_best_prob, current_best_dist):
    # if the probabilities are basically equal (float noise), the closer cell wins
    probs_are_tied = math.isclose(new_prob, current_best_prob, rel_tol=1e-9)
    if probs_are_tied:
        return new_dist < current_best_dist

    # otherwise the higher probability wins
    return new_prob > current_best_prob


def find_top_two(prob_matrix, open_squares, locbot):
    A = None  # cell with the highest probability so far
    B = None  # cell with the second highest so far
    P_A = -1  # A's probability
    P_B = -1  # B's probability
    D_A = float('inf')  # distance from the bot to A
    D_B = float('inf')  # distance from the bot to B

    for (r, c) in open_squares:
        p = prob_matrix[r][c]
        d = getEuclideanDistance(locbot, (r, c))

        if beats(p, d, P_A, D_A):
            # new best: old best drops to second place
            B, P_B, D_B = A, P_A, D_A
            A, P_A, D_A = (r, c), p, d
        elif beats(p, d, P_B, D_B):
            B, P_B, D_B = (r, c), p, d

    return A, B


def get_target(prob_matrix, open_squares, locbot, verbose=False):
    loc_a, loc_b = find_top_two(prob_matrix, open_squares, locbot)
    p_a = prob_matrix[loc_a[0]][loc_a[1]]
    p_b = prob_matrix[loc_b[0]][loc_b[1]]

    s_to_loc_a = getEuclideanDistance(locbot, loc_a)
    s_to_loc_b = getEuclideanDistance(locbot, loc_b)
    loc_a_to_loc_b = getEuclideanDistance(loc_a, loc_b)

    opt1 = p_a * s_to_loc_a + p_b * (s_to_loc_a + loc_a_to_loc_b)
    opt2 = p_b * s_to_loc_b + p_a * (s_to_loc_b + loc_a_to_loc_b)

    if verbose:
        print("\n\nTarget Calculations:")
        print("LocA:", loc_a)
        print("LocB:", loc_b)
        print("p_a:", p_a)
        print("p_b:", p_b)
        print("s_to_loc_a:", s_to_loc_a)
        print("s_to_loc_b:", s_to_loc_b)
        print("loc_a_to_loc_b:", loc_a_to_loc_b)
        print("opt1:", opt1)
        print("opt2:", opt2)
        print(f"{loc_a} with backup {loc_b}" if opt1 <= opt2 else f"{loc_b} with backup {loc_a}")
        print("\n\n")

    if opt1 <= opt2:
        return loc_a, loc_b
    else:
        return loc_b, loc_a


def run_botB2(ship, LocBot, LostBot, alpha, pathfinder, scanCost=0.5, travelCost=1, verbose=False, recorder = None):
    outcome = -1
    distance_traveled = 0
    scans = 0
    total_cost = 0.0

    # initialization. Creates prob matrix, sets all open spots to 1, and sets current locbot position to 0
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
            outcome = 0  # found lost bot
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

        if verbose:
            print_probMatrix(prob_matrix, open_squares, LocBot, LostBot)

        target, backup = get_target(prob_matrix, open_squares, LocBot, verbose)

        if verbose:
            print("Target:", target)

        path = pathfinder.find_path(ship, LocBot, target)

        if not path:
            if verbose:
                print("No Path! Switching to backup")
            path = pathfinder.find_path(ship, LocBot, backup)

        if not path:
            print("No path found ??? Terminating")
            break

        for step in path[1:]:
            LocBot = step
            distance_traveled += 1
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
        outcome = 1  # did not find lost bot
    return outcome, distance_traveled, scans, 0, total_cost, 0


if __name__ == "__main__":
    ship = Ship(10)
    pathfinder = Pathfinder()

    LocBot = ship.get_random_open_cell()
    LostBot = ship.get_random_open_cell(exclude={LocBot})

    print("LocBot start:", LocBot)
    print("LostBot start:", LostBot)
    print()

    result = run_botB2(ship, LocBot, LostBot, 0.5, pathfinder, verbose=True)
    print("Result: ", result)