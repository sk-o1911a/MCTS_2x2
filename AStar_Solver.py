import numpy as np
import heapq
from Rubik2x2Env import (
    apply_move_idx,
    is_solved,
    NUM_ACTIONS,
    MOVE_FUNCS,
    solved_cube
)

class AStarSolver:
    def __init__(self, max_depth=10, heuristic_type="misplaced"):
        self.max_depth = max_depth
        self.heuristic_type = heuristic_type
        self.goal_state = solved_cube()
        
    def _cube_to_tuple(self, cube):
        """Convert cube state to hashable tuple"""
        return tuple(cube.flatten())
    
    def _heuristic(self, cube):
        """
        Heuristic function to estimate distance to goal
        - misplaced: count misplaced stickers
        - manhattan: sum of Manhattan distances (approximation)
        """
        if self.heuristic_type == "misplaced":
            # Count number of misplaced stickers
            return np.sum(cube != self.goal_state)
        
        elif self.heuristic_type == "manhattan":
            # Approximate Manhattan distance for each sticker
            misplaced = np.sum(cube != self.goal_state)
            # Divide by 4 as rough estimate (4 stickers can be fixed per move)
            return misplaced / 4.0
        
        else:  # default
            return np.sum(cube != self.goal_state)
    
    def solve(self, initial_cube):
        """
        Solve Rubik's cube using A* algorithm
        Returns: (solution_actions, solution_names, solved)
        """
        if is_solved(initial_cube):
            return [], [], True
            
        # Priority queue: (f_score, g_score, cube_tuple, cube, path)
        # f_score = g_score + h_score
        h_initial = self._heuristic(initial_cube)
        initial_tuple = self._cube_to_tuple(initial_cube)
        
        pq = [(h_initial, 0, initial_tuple, initial_cube, [])]
        visited = {}
        visited[initial_tuple] = 0  # g_score
        
        while pq:
            f_score, g_score, _, current_cube, path = heapq.heappop(pq)
            
            if len(path) >= self.max_depth:
                continue
            
            cube_tuple = self._cube_to_tuple(current_cube)
            
            # Skip if we've found a better path to this state
            if cube_tuple in visited and visited[cube_tuple] < g_score:
                continue
                
            for action in range(NUM_ACTIONS):
                new_cube = apply_move_idx(current_cube, action)
                new_g_score = g_score + 1
                
                if is_solved(new_cube):
                    solution_actions = path + [action]
                    solution_names = [MOVE_FUNCS[a][0] for a in solution_actions]
                    return solution_actions, solution_names, True
                
                new_tuple = self._cube_to_tuple(new_cube)
                
                # Only add if this is a better path
                if new_tuple not in visited or visited[new_tuple] > new_g_score:
                    visited[new_tuple] = new_g_score
                    h_score = self._heuristic(new_cube)
                    new_f_score = new_g_score + h_score
                    heapq.heappush(pq, (new_f_score, new_g_score, new_tuple, new_cube, path + [action]))
        
        return [], [], False
    
    def solve_with_stats(self, initial_cube):
        """Solve with additional statistics"""
        if is_solved(initial_cube):
            return [], [], True, 0, 1
            
        h_initial = self._heuristic(initial_cube)
        initial_tuple = self._cube_to_tuple(initial_cube)
        
        pq = [(h_initial, 0, initial_tuple, initial_cube, [])]
        visited = {}
        visited[initial_tuple] = 0
        nodes_explored = 0
        
        while pq:
            f_score, g_score, _, current_cube, path = heapq.heappop(pq)
            nodes_explored += 1
            
            if len(path) >= self.max_depth:
                continue
            
            cube_tuple = self._cube_to_tuple(current_cube)
            
            if cube_tuple in visited and visited[cube_tuple] < g_score:
                continue
                
            for action in range(NUM_ACTIONS):
                new_cube = apply_move_idx(current_cube, action)
                new_g_score = g_score + 1
                
                if is_solved(new_cube):
                    solution_actions = path + [action]
                    solution_names = [MOVE_FUNCS[a][0] for a in solution_actions]
                    return solution_actions, solution_names, True, nodes_explored, len(visited)
                
                new_tuple = self._cube_to_tuple(new_cube)
                
                if new_tuple not in visited or visited[new_tuple] > new_g_score:
                    visited[new_tuple] = new_g_score
                    h_score = self._heuristic(new_cube)
                    new_f_score = new_g_score + h_score
                    heapq.heappush(pq, (new_f_score, new_g_score, new_tuple, new_cube, path + [action]))
        
        return [], [], False, nodes_explored, len(visited)