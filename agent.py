import numpy as np
import heapq

class SingleAgent:
    def __init__(self, agent_id=0, shared_map=None, start_pos=(2,2), occupancy_grid=None, *args, **kwargs):
        self.agent_id = agent_id
        self.shared_map = occupancy_grid if occupancy_grid is not None else shared_map
        self.max_sensor_range = 10 
        self.path = []
        self.visits = {} 
        
        self.total_steps = 0
        self.last_check_step = -300 
        self.stuck_counter = 0
        
        self.last_coverage = 0.0
        self.steps_without_discovery = 0
        
        self.DIR_MAP = {0: (0, 1), 1: (1, 0), 2: (0, -1), 3: (-1, 0)}
        self.DIR_STR = {0: "NORTH", 1: "EAST", 2: "SOUTH", 3: "WEST"}

    def update_map(self, x, y, direction, distance):
        if self.shared_map is None: return
        dx, dy = self.DIR_MAP[direction]
        
        self.shared_map.update_cell(x, y, 'free', delta=0.5)
        
        actual_dist = min(int(distance), self.max_sensor_range)
        for i in range(1, actual_dist):
            self.shared_map.update_cell(int(x + dx*i), int(y + dy*i), 'free', delta=0.49)
            
        if distance < self.max_sensor_range:
            self.shared_map.update_cell(int(x + dx*distance), int(y + dy*distance), 'occupied', delta=0.49)

    def get_coverage(self):
        grid = self.shared_map.grid
        known = np.sum((grid < 0.45) | (grid > 0.55))
        return known / (self.shared_map.width * self.shared_map.height)

    def find_optimal_path(self, start_x, start_y, start_dir, current_coverage, emergency=False):
        pq = [(0, int(start_x), int(start_y))]
        visited = {(int(start_x), int(start_y)): (0, None)}
        target = None
        
        base_dirs = [(self.DIR_MAP[start_dir], 0), (self.DIR_MAP[(start_dir+1)%4], 1),
                     (self.DIR_MAP[(start_dir-1)%4], 1), (self.DIR_MAP[(start_dir+2)%4], 3)]
        
        # Dinamik Budama (Adaptive Cost Pruning)
        # Kesme eşiği 0.88'e, daraltılmış yarıçap 50'ye çıkarıldı.
        pruning_limit = 120 if current_coverage < 0.88 else 50

        while pq:
            cost, cx, cy = heapq.heappop(pq)
            
            if cost > pruning_limit and not emergency:
                continue

            if 0.45 <= self.shared_map.grid[cy, cx] <= 0.55:
                target = (cx, cy)
                break
                
            for (dx, dy), turn_cost in base_dirs:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < self.shared_map.width and 0 <= ny < self.shared_map.height:
                    if self.shared_map.grid[ny, nx] < 0.58:
                        v_count = self.visits.get((nx, ny), 0)
                        
                        penalty = 5 if not emergency else 0
                        step_cost = 1 + turn_cost + (v_count * penalty)
                        
                        new_cost = cost + step_cost
                        if (nx, ny) not in visited or new_cost < visited[(nx, ny)][0]:
                            visited[(nx, ny)] = (new_cost, (cx, cy))
                            heapq.heappush(pq, (new_cost, nx, ny))
        
        if not target: return []
        path = []
        curr = target
        while curr != (int(start_x), int(start_y)):
            path.append(curr); curr = visited[curr][1]
        path.reverse()
        return path

    def step(self, observation):
        self.total_steps += 1
        curr_x, curr_y = observation['x'], observation['y']
        curr_dir = observation['direction']
        dist = observation['sensor_distance']
        
        self.visits[(curr_x, curr_y)] = self.visits.get((curr_x, curr_y), 0) + 1
        self.update_map(curr_x, curr_y, curr_dir, dist)
        
        cov = self.get_coverage()

        if cov > self.last_coverage + 0.001:
            self.steps_without_discovery = 0
            self.last_coverage = cov
        else:
            self.steps_without_discovery += 1

        # Durum Denetimi ve Görev Sonlandırma
        if cov >= 0.91 or (cov >= 0.885 and self.steps_without_discovery > 45):
            if (self.total_steps - self.last_check_step) > 200:
                self.last_check_step = self.total_steps
                return "CHECK_MAP"

        if self.path and self.shared_map.grid[self.path[0][1], self.path[0][0]] >= 0.58:
            self.path = []

        if not self.path:
            self.path = self.find_optimal_path(curr_x, curr_y, curr_dir, cov, emergency=False)
            
            if not self.path:
                self.stuck_counter += 1
                self.path = self.find_optimal_path(curr_x, curr_y, curr_dir, cov, emergency=True)
            else:
                self.stuck_counter = 0

        # Failsafe Navigasyon Bloğu
        if not self.path:
            self.stuck_counter += 1
            if cov >= 0.875 and (self.total_steps - self.last_check_step) > 200:
                self.last_check_step = self.total_steps
                return "CHECK_MAP"
                
            if dist > 1.0: return "MOVE" 
            return self.DIR_STR[(curr_dir + 1) % 4]

        self.stuck_counter = 0
        nx, ny = self.path.pop(0)
        target_dir = 0
        
        if nx > curr_x: target_dir = 1
        elif nx < curr_x: target_dir = 3
        elif ny > curr_y: target_dir = 0
        elif ny < curr_y: target_dir = 2
        
        if curr_dir == target_dir:
            if dist <= 1.0: 
                self.path = []
                return self.DIR_STR[(curr_dir + 1) % 4]
            return "MOVE"
        else:
            self.path.insert(0, (nx, ny))
            return self.DIR_STR[target_dir]

    def render_custom_visualization(self, ax):
        pass