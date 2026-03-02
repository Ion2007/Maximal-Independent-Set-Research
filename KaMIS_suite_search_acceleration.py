import random
import time
from abc import ABC, abstractmethod

class SearchAlgorithm(ABC):
    """
    Abstract base class for local search algorithms focusing on combinatorial optimization
    (e.g., Maximum Independent Set, Vertex Cover, TSP).
    """

    def __init__(self, objective_func):
        """
        :param objective_func: A function that takes a solution and returns its objective value (to maximize).
        """
        self.objective_func = objective_func

    @abstractmethod
    def get_insertions(self, solution):
        """Return a list of valid insertion moves."""
        pass

    @abstractmethod
    def get_deletions(self, solution):
        """Return a list of valid deletion moves."""
        pass

    @abstractmethod
    def get_swaps(self, solution):
        """Return a list of valid swap moves."""
        pass

    @abstractmethod
    def apply_insertion(self, solution, move):
        """Apply an insertion move to the solution."""
        pass

    @abstractmethod
    def apply_deletion(self, solution, move):
        """Apply a deletion move to the solution."""
        pass

    @abstractmethod
    def apply_swap(self, solution, move):
        """Apply a swap move to the solution."""
        pass


class StochasticLocalSearch(SearchAlgorithm):
    """
    A generic Stochastic Local Search implementation that incorporates parameters
    for node insertions, deletions, swaps, and plateau search.
    """

    def run(self, initial_solution, max_iterations=1000, max_plateau_search=50,
            allow_insertions=True, allow_deletions=True, allow_swaps=True,
            perturbation_size=2):
        """
        Executes the search algorithm.

        :param initial_solution: The starting state.
        :param max_iterations: Total number of iterations before stopping.
        :param max_plateau_search: Maximum consecutive steps allowed without an objective improvement (plateau limit).
        :param allow_insertions: Boolean flag enabling insertion moves.
        :param allow_deletions: Boolean flag enabling deletion moves (often used to escape local optima).
        :param allow_swaps: Boolean flag enabling swap moves (plateau moves).
        :param perturbation_size: Number of deletions to perform when a plateau is exhausted to escape local optimum.
        :return: best_solution_found, best_objective_value
        """
        current_solution = initial_solution
        best_solution = self.clone_solution(current_solution)
        best_obj = self.objective_func(best_solution)

        plateau_steps = 0

        for iteration in range(max_iterations):
            current_obj = self.objective_func(current_solution)
            improved = False

            # 1. Try improving the solution using INSERTIONS (if we are maximizing size)
            if allow_insertions:
                insertions = self.get_insertions(current_solution)
                if insertions:
                    # Pick a random valid insertion for stochastic behavior
                    move = random.choice(insertions)
                    current_solution = self.apply_insertion(current_solution, move)
                    improved = True
                    plateau_steps = 0

            # Update best found solution
            new_obj = self.objective_func(current_solution)
            if new_obj > best_obj:
                best_solution = self.clone_solution(current_solution)
                best_obj = new_obj

            if improved:
                continue

            # 2. Try PLATEAU SEARCH using SWAPS
            # If insertions weren't possible, the solution might be maximal. 
            # We attempt swaps to navigate the plateau.
            if allow_swaps and not improved and plateau_steps < max_plateau_search:
                swaps = self.get_swaps(current_solution)
                if swaps:
                    move = random.choice(swaps)
                    current_solution = self.apply_swap(current_solution, move)
                    plateau_steps += 1
                    improved = True # Not strictly improved in objective, but we made a valid move

            # 3. Try to escape local optima using DELETIONS (Perturbation)
            if allow_deletions and plateau_steps >= max_plateau_search:
                for _ in range(perturbation_size):
                    deletions = self.get_deletions(current_solution)
                    if deletions:
                        move = random.choice(deletions)
                        current_solution = self.apply_deletion(current_solution, move)
                plateau_steps = 0  # Reset plateau steps after perturbation
                improved = True

            # If no moves are possible and we are stuck, terminate early
            if not improved and not allow_deletions and plateau_steps >= max_plateau_search:
                break

        return best_solution, best_obj

    @abstractmethod
    def clone_solution(self, solution):
        pass


# =========================================================
# Example Implementation for Maximum Independent Set (MIS)
# =========================================================

class IndependentSetSearch(StochasticLocalSearch):
    def __init__(self, graph):
        """
        :param graph: Adjacency list representation of a graph {node: set(neighbors)}
        """
        self.graph = graph
        super().__init__(objective_func=lambda sol: len(sol))

    def clone_solution(self, solution):
        return set(solution)

    def get_insertions(self, solution):
        """Find nodes that can be inserted while maintaining the independent set property."""
        candidates = []
        for v in self.graph:
            if v not in solution:
                if not any(u in solution for u in self.graph[v]):
                    candidates.append(v)
        return candidates

    def get_deletions(self, solution):
        """Any node currently in the solution can be deleted."""
        return list(solution)

    def get_swaps(self, solution):
        """
        Find 1-to-1 swaps (Plateau moves): Remove a node in the solution, and insert a node
        outside the solution. This is valid if the node being inserted is completely independent
        except for exactly ONE neighbor that is currently in the solution.
        """
        swaps = []
        for v in self.graph:
            if v not in solution:
                neighbors_in_sol = [u for u in self.graph[v] if u in solution]
                if len(neighbors_in_sol) == 1:
                    u = neighbors_in_sol[0]
                    swaps.append((u, v))  # (node to remove, node to add)
        return swaps

    def apply_insertion(self, solution, move):
        sol_copy = self.clone_solution(solution)
        sol_copy.add(move)
        return sol_copy

    def apply_deletion(self, solution, move):
        sol_copy = self.clone_solution(solution)
        sol_copy.remove(move)
        return sol_copy

    def apply_swap(self, solution, move):
        u, v = move
        sol_copy = self.clone_solution(solution)
        sol_copy.remove(u)
        sol_copy.add(v)
        return sol_copy


if __name__ == "__main__":
    # Create a small sample graph: A cycle of 6 nodes
    # C6: 0-1-2-3-4-5-0
    # Expected Maximum Independent Set size is 3 (e.g., {0, 2, 4})
    
    num_nodes = 6
    sample_graph = {i: set() for i in range(num_nodes)}
    edges = [(0,1), (1,2), (2,3), (3,4), (4,5), (5,0)]
    
    for u, v in edges:
        sample_graph[u].add(v)
        sample_graph[v].add(u)

    print("Graph Adjacency:", sample_graph)
    
    # Initialize the search algorithm
    mis_search = IndependentSetSearch(sample_graph)
    
    # Start with an empty solution
    initial_sol = set()
    
    print("\n--- Running Local Search ---")
    best_sol, best_val = mis_search.run(
        initial_solution=initial_sol,
        max_iterations=100,
        max_plateau_search=10,    # Max swaps on a plateau
        allow_insertions=True,    # Build up the set
        allow_deletions=True,     # Allow jumping out of local optima
        allow_swaps=True,         # Move along plateau (same objective value)
        perturbation_size=1       # Remove 1 node during perturbation
    )
    
    print(f"Best Independent Set Found: {best_sol}")
    print(f"Max Objective Value: {best_val}")
