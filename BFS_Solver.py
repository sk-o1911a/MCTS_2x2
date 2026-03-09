import numpy as np
from collections import deque
from Rubik2x2Env import (
    Rubik2x2Env,
    apply_move_idx,
    is_solved,
    NUM_ACTIONS,
    MOVE_FUNCS
)

class BFSSolver:
    def __init__(self, max_depth=10):
        self.max_depth = max_depth
        
    def _cube_to_tuple(self, cube):
        """Convert cube state to hashable tuple"""
        return tuple(cube.flatten())
    
    def solve(self, initial_cube):
        """
        Solve Rubik's cube using BFS
        Returns: (solution_actions, solution_names, solved)
        """
        if is_solved(initial_cube):
            return [], [], True
            
        queue = deque([(initial_cube, [])])
        visited = {self._cube_to_tuple(initial_cube)}
        
        while queue:
            current_cube, path = queue.popleft()
            
            # Check depth limit
            if len(path) >= self.max_depth:
                continue
                
            # Try all possible moves
            for action in range(NUM_ACTIONS):
                new_cube = apply_move_idx(current_cube, action)
                
                # Check if solved
                if is_solved(new_cube):
                    solution_actions = path + [action]
                    solution_names = [MOVE_FUNCS[a][0] for a in solution_actions]
                    return solution_actions, solution_names, True
                
                # Add to queue if not visited
                cube_tuple = self._cube_to_tuple(new_cube)
                if cube_tuple not in visited:
                    visited.add(cube_tuple)
                    queue.append((new_cube, path + [action]))
        
        # No solution found within max_depth
        return [], [], False
    
    def solve_with_stats(self, initial_cube):
        """Solve with additional statistics"""
        if is_solved(initial_cube):
            return [], [], True, 0, 1
            
        queue = deque([(initial_cube, [])])
        visited = {self._cube_to_tuple(initial_cube)}
        nodes_explored = 0
        
        while queue:
            current_cube, path = queue.popleft()
            nodes_explored += 1
            
            if len(path) >= self.max_depth:
                continue
                
            for action in range(NUM_ACTIONS):
                new_cube = apply_move_idx(current_cube, action)
                
                if is_solved(new_cube):
                    solution_actions = path + [action]
                    solution_names = [MOVE_FUNCS[a][0] for a in solution_actions]
                    return solution_actions, solution_names, True, nodes_explored, len(visited)
                
                cube_tuple = self._cube_to_tuple(new_cube)
                if cube_tuple not in visited:
                    visited.add(cube_tuple)
                    queue.append((new_cube, path + [action]))
        
        return [], [], False, nodes_explored, len(visited)