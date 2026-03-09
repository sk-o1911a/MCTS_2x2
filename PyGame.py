import pygame
import sys
import torch
import numpy as np
import threading

from Rubik2x2Env import (
    Rubik2x2Env,
    solved_cube,
    MOVE_FUNCS,
    NUM_ACTIONS,
    encode_onehot,
    is_solved,
)
from Resnet import ResNetPolicyValueNet
from MCTS_Core import MCTS
from Action_MCTS import pick_action_from_mcts

pygame.init()

# Window setting
WIDTH, HEIGHT = 1250, 850
SCREEN = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Rubik's Cube 2x2 - EGCAN Solver")

# Fonts
FONT = pygame.font.SysFont("consolas", 18)
FONT_SMALL = pygame.font.SysFont("consolas", 14)
FONT_LARGE = pygame.font.SysFont("consolas", 26, bold=True)
FONT_TITLE = pygame.font.SysFont("consolas", 32, bold=True)

CLOCK = pygame.time.Clock()

# Colors
BG_COLOR = (45, 52, 54)
PANEL_COLOR = (30, 39, 46)
PANEL_BORDER = (99, 110, 114)

CUBE_COLORS = {
    0: (255, 255, 255),  # U - White
    1: (255, 140, 0),  # R - Orange
    2: (0, 180, 0),  # F - Green
    3: (255, 220, 0),  # D - Yellow
    4: (0, 100, 255),  # L - Blue
    5: (220, 20, 20),  # B - Red
}

BTN_COLORS = {
    "normal": (99, 110, 114),
    "hover": (130, 140, 145),
    "active": (0, 184, 148),
    "danger": (214, 48, 49),
    "warning": (253, 203, 110),
    "success": (0, 184, 148),
    "disabled": (60, 60, 60),
}

TEXT_COLOR = (255, 255, 255)
TEXT_DARK = (45, 52, 54)

# Display
TILE = 45
MARGIN = 4
CUBE_OFFSET_X = 150
CUBE_OFFSET_Y = 100
FACE_GAP_VERTICAL = 35

FACE_POS = {
    "U": (WIDTH // 2 - 1.5 * TILE + CUBE_OFFSET_X, CUBE_OFFSET_Y),
    "L": (WIDTH // 2 - 4.5 * TILE - 40 + CUBE_OFFSET_X, CUBE_OFFSET_Y + 3 * TILE + FACE_GAP_VERTICAL),
    "F": (WIDTH // 2 - 1.5 * TILE + CUBE_OFFSET_X, CUBE_OFFSET_Y + 3 * TILE + FACE_GAP_VERTICAL),
    "R": (WIDTH // 2 + 1.5 * TILE + 40 + CUBE_OFFSET_X, CUBE_OFFSET_Y + 3 * TILE + FACE_GAP_VERTICAL),
    "B": (WIDTH // 2 + 4.5 * TILE + 80 + CUBE_OFFSET_X, CUBE_OFFSET_Y + 3 * TILE + FACE_GAP_VERTICAL),
    "D": (WIDTH // 2 - 1.5 * TILE + CUBE_OFFSET_X, CUBE_OFFSET_Y + 6 * TILE + 2 * FACE_GAP_VERTICAL),
}

FACE_LABEL_COLORS = {
    "U": (200, 200, 200), "R": (255, 160, 50), "F": (50, 200, 50),
    "D": (255, 230, 50), "L": (80, 130, 255), "B": (255, 80, 80),
}


# UI
class Button:
    def __init__(self, x, y, w, h, text, callback=None, color="normal", font=None):
        self.rect = pygame.Rect(x, y, w, h)
        self.text = text
        self.callback = callback
        self.color_key = color
        self.font = font or FONT
        self.hover = False
        self.enabled = True

    def draw(self, surface):
        if not self.enabled:
            color = BTN_COLORS["disabled"]
            text_color = (100, 100, 100)
        elif self.hover:
            color = BTN_COLORS.get("hover", (130, 140, 145))
            text_color = TEXT_COLOR
        else:
            color = BTN_COLORS.get(self.color_key, BTN_COLORS["normal"])
            text_color = TEXT_COLOR if self.color_key != "warning" else TEXT_DARK

        pygame.draw.rect(surface, color, self.rect, border_radius=8)
        pygame.draw.rect(surface, (200, 200, 200), self.rect, 2, border_radius=8)

        txt = self.font.render(self.text, True, text_color)
        txt_rect = txt.get_rect(center=self.rect.center)
        surface.blit(txt, txt_rect)

    def handle_event(self, event):
        if not self.enabled:
            return False
        if event.type == pygame.MOUSEMOTION:
            self.hover = self.rect.collidepoint(event.pos)
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos) and self.callback:
                self.callback()
                return True
        return False


class InputBox:
    def __init__(self, x, y, w, h, text="", label=""):
        self.rect = pygame.Rect(x, y, w, h)
        self.text = text
        self.label = label
        self.active = False

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN:
            self.active = self.rect.collidepoint(event.pos)
        elif event.type == pygame.KEYDOWN and self.active:
            if event.key == pygame.K_RETURN:
                self.active = False
            elif event.key == pygame.K_BACKSPACE:
                self.text = self.text[:-1]
            elif event.unicode.isdigit() and len(self.text) < 3:
                self.text += event.unicode

    def draw(self, surface, panel_x=0, panel_w=0):
        if self.label:
            lbl = FONT_SMALL.render(self.label, True, TEXT_COLOR)
            if panel_w > 0:
                lbl_x = panel_x + (panel_w - lbl.get_width()) // 2
            else:
                lbl_x = self.rect.x
            surface.blit(lbl, (lbl_x, self.rect.y - 22))

        color = (255, 255, 255) if not self.active else (255, 255, 200)
        border_color = (100, 100, 100) if not self.active else (0, 184, 148)

        pygame.draw.rect(surface, color, self.rect, border_radius=5)
        pygame.draw.rect(surface, border_color, self.rect, 2, border_radius=5)

        txt = FONT.render(self.text, True, TEXT_DARK)
        txt_rect = txt.get_rect(center=self.rect.center)
        surface.blit(txt, txt_rect)

    def get_value(self, default=5):
        try:
            return max(1, min(int(self.text), 50))
        except:
            return default


class Slider:
    def __init__(self, x, y, w, min_val, max_val, initial, label=""):
        self.rect = pygame.Rect(x, y, w, 20)
        self.min_val = min_val
        self.max_val = max_val
        self.value = initial
        self.label = label
        self.dragging = False

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN:
            if self.rect.collidepoint(event.pos):
                self.dragging = True
                self._update_value(event.pos[0])
        elif event.type == pygame.MOUSEBUTTONUP:
            self.dragging = False
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            self._update_value(event.pos[0])

    def _update_value(self, mouse_x):
        ratio = (mouse_x - self.rect.x) / self.rect.width
        ratio = max(0, min(1, ratio))
        self.value = int(self.min_val + ratio * (self.max_val - self.min_val))

    def draw(self, surface, panel_x=0, panel_w=0):
        if self.label:
            lbl_text = f"{self.label}: {self.value}"
            lbl = FONT_SMALL.render(lbl_text, True, TEXT_COLOR)
            if panel_w > 0:
                lbl_x = panel_x + (panel_w - lbl.get_width()) // 2
            else:
                lbl_x = self.rect.x
            surface.blit(lbl, (lbl_x, self.rect.y - 22))

        pygame.draw.rect(surface, (80, 80, 80), self.rect, border_radius=10)
        ratio = (self.value - self.min_val) / (self.max_val - self.min_val)
        filled_width = int(self.rect.width * ratio)
        filled_rect = pygame.Rect(self.rect.x, self.rect.y, filled_width, self.rect.height)
        pygame.draw.rect(surface, (0, 184, 148), filled_rect, border_radius=10)

        handle_x = self.rect.x + filled_width
        pygame.draw.circle(surface, (255, 255, 255), (handle_x, self.rect.centery), 12)
        pygame.draw.circle(surface, (0, 184, 148), (handle_x, self.rect.centery), 8)



def draw_face(surface, cube, face_idx, face_name):
    ox, oy = FACE_POS[face_name]
    face = cube[face_idx]

    for r in range(2):
        for c in range(2):
            color_id = int(face[r, c])
            color = CUBE_COLORS.get(color_id, (128, 128, 128))
            x = ox + c * (TILE + MARGIN)
            y = oy + r * (TILE + MARGIN)

            pygame.draw.rect(surface, (20, 20, 20), (x + 3, y + 3, TILE, TILE), border_radius=5)
            pygame.draw.rect(surface, color, (x, y, TILE, TILE), border_radius=5)
            pygame.draw.rect(surface, (30, 30, 30), (x, y, TILE, TILE), 2, border_radius=5)

    label_color = FACE_LABEL_COLORS.get(face_name, TEXT_COLOR)
    label = FONT.render(face_name, True, label_color)
    label_x = ox + (2 * TILE + MARGIN) // 2 - label.get_width() // 2
    surface.blit(label, (label_x, oy - 25))


def draw_cube(surface, env):
    cube = env.cube
    draw_face(surface, cube, 0, "U")
    draw_face(surface, cube, 4, "L")
    draw_face(surface, cube, 2, "F")
    draw_face(surface, cube, 1, "R")
    draw_face(surface, cube, 5, "B")
    draw_face(surface, cube, 3, "D")


def draw_panel(surface, x, y, w, h, title=""):
    panel_rect = pygame.Rect(x, y, w, h)
    pygame.draw.rect(surface, PANEL_COLOR, panel_rect, border_radius=10)
    pygame.draw.rect(surface, PANEL_BORDER, panel_rect, 2, border_radius=10)

    if title:
        title_surf = FONT.render(title, True, TEXT_COLOR)
        title_x = x + (w - title_surf.get_width()) // 2
        surface.blit(title_surf, (title_x, y + 10))
        pygame.draw.line(surface, PANEL_BORDER, (x + 10, y + 35), (x + w - 10, y + 35), 1)

    return y + 45 if title else y + 10


def draw_status_panel(surface, env, solving, is_thinking, formula, move_count, moves_remaining, scramble_text):
    panel_x, panel_y = 240, HEIGHT - 180
    panel_w, panel_h = WIDTH - 260, 160


    content_y = draw_panel(surface, panel_x, panel_y, panel_w, panel_h, "Status")
    center_x = panel_x + panel_w // 2

    # Status
    if is_thinking:
        status_text = "AI is thinking..."
        status_color = (253, 203, 110)
    elif is_solved(env.cube):
        status_text = "SOLVED!"
        status_color = (0, 230, 118)
    else:
        status_text = "Not Solved"
        status_color = (255, 118, 117)

    status_surf = FONT_LARGE.render(status_text, True, status_color)
    status_rect = status_surf.get_rect(center=(center_x, content_y))
    surface.blit(status_surf, status_rect)

    info_y = content_y + 35
    
    # Scramble formula
    if scramble_text:
        scram_lbl = FONT_SMALL.render(f"Scramble: {scramble_text}", True, (255, 160, 122))
        scram_rect = scram_lbl.get_rect(center=(center_x, info_y))
        surface.blit(scram_lbl, scram_rect)
        info_y += 20

    # Steps info
    steps_text = f"Steps Taken: {env.steps}"
    steps_surf = FONT.render(steps_text, True, (200, 200, 200))
    steps_rect = steps_surf.get_rect(center=(center_x, info_y))
    surface.blit(steps_surf, steps_rect)

    if solving:
        anim_text = f"⟳ Playing Solution... ({moves_remaining} left)"
        anim_surf = FONT.render(anim_text, True, (116, 185, 255))
        anim_rect = anim_surf.get_rect(center=(center_x, info_y + 25))
        surface.blit(anim_surf, anim_rect)

    # Solution formula
    formula_y = info_y + 45
    if formula and not is_thinking:
        lbl = FONT_SMALL.render("Solution:", True, (150, 150, 150))
        surface.blit(lbl, (panel_x + 20, formula_y))

        max_width = panel_w - 120
        words = formula.split()
        lines = []
        current = ""
        for word in words:
            test = current + " " + word if current else word
            if FONT_SMALL.size(test)[0] < max_width:
                current = test
            else:
                lines.append(current)
                current = word
        if current: lines.append(current)

        for i, line in enumerate(lines[:2]):
            line_surf = FONT_SMALL.render(line, True, (129, 236, 236))
            surface.blit(line_surf, (panel_x + 100, formula_y + i * 18))

        if len(lines) > 2:
            surface.blit(FONT_SMALL.render("...", True, (150, 150, 150)), (panel_x + 100, formula_y + 36))


# Logic
def solve_with_mcts(env, model, device, num_simulations=500, max_steps=40):
    temp_env = Rubik2x2Env(scramble_len=1, max_steps=150, use_action_mask=True)
    temp_env.cube = env.cube.copy()
    temp_env.steps = 0
    temp_env._last_action = None
    temp_env._last_face = -1
    temp_env._last_face_count = 0

    obs = encode_onehot(temp_env.cube)
    action_mask = temp_env._legal_action_mask()

    mcts = MCTS(
        model=model,
        num_actions=temp_env.action_space.n,
        num_simulations=num_simulations,
        device=device,
    )

    actions = []
    names = []

    for _ in range(max_steps):
        if is_solved(temp_env.cube):
            break

        visit_counts = mcts.run(temp_env.cube, obs, action_mask)
        act = pick_action_from_mcts(visit_counts, mode="greedy", temperature=1.0)

        obs, _, terminated, _, info = temp_env.step(act)
        action_mask = info.get("action_mask", None)

        actions.append(act)
        names.append(MOVE_FUNCS[act][0])

        if terminated:
            break

    formula = " ".join(names)
    return actions, formula



def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[PyGame] Using device: {device}")

    model = ResNetPolicyValueNet(
        num_colors=6,
        hidden_dim=256, 
        num_res_blocks=5,
        num_actions=18,
        dropout=0.2
    ).to(device)

    model_loaded = False
    try:
        state = torch.load("rubik2x2.pt", map_location=device)
        model.load_state_dict(state)
        model.eval()
        model_loaded = True
        print("[PyGame] Loaded rubik2x2.pt")
    except Exception as e:
        print(f"[PyGame] Error: {e}")

    env = Rubik2x2Env(scramble_len=5, max_steps=150, use_action_mask=True)
    env.reset()

    solve_formula = ""
    current_scramble = "" 
    solve_moves = []
    play_solve = False
    next_move_time = 0
    move_count = 0
    is_thinking = False

    def run_solver_logic():
        nonlocal solve_moves, solve_formula, play_solve, move_count, is_thinking, next_move_time
        try:
            actions, formula = solve_with_mcts(
                env, model, device, num_simulations=300, max_steps=40
            )
            solve_moves = actions
            solve_formula = formula
            move_count = len(actions)
            if move_count > 0:
                play_solve = True
                next_move_time = pygame.time.get_ticks() + 500
            else:
                solve_formula = "Failed / Already Solved"
        except Exception as e:
            solve_formula = "Error!"
            print(e)
        finally:
            is_thinking = False

    def do_solve():
        nonlocal solve_formula, is_thinking
        if is_thinking: return
        if not model_loaded:
            solve_formula = "Model not loaded!"
            return
        if is_solved(env.cube):
            solve_formula = "Already solved!"
            return
        solve_formula = "Thinking..."
        is_thinking = True
        t = threading.Thread(target=run_solver_logic)
        t.daemon = True
        t.start()

    def do_scramble():
        if is_thinking: return
        nonlocal solve_formula, solve_moves, play_solve, move_count, current_scramble

        env.cube = solved_cube()
        env.steps = 0
        
        k = input_scramble.get_value(5)
        scramble_moves_list = []

        for _ in range(k):
            action = np.random.randint(0, NUM_ACTIONS)
            env.step(action)
            scramble_moves_list.append(MOVE_FUNCS[action][0])
        
        env.steps = 0    
        current_scramble = " ".join(scramble_moves_list)
        
        solve_formula, solve_moves, play_solve, move_count = "", [], False, 0

    def do_reset():
        if is_thinking: return
        nonlocal solve_formula, solve_moves, play_solve, move_count, current_scramble
        env.cube = solved_cube()
        env.steps = 0
        current_scramble = ""
        solve_formula, solve_moves, play_solve, move_count = "", [], False, 0

    def do_stop():
        if is_thinking: return
        nonlocal play_solve, solve_moves
        play_solve = False
        solve_moves = []

    # UI setup
    buttons = []

    move_panel_x, move_panel_y = 20, 50
    move_panel_w, move_panel_h = 200, 380
    move_groups = [
        [("U", 0), ("U'", 1), ("U2", 2)], [("R", 3), ("R'", 4), ("R2", 5)],
        [("F", 6), ("F'", 7), ("F2", 8)], [("L", 9), ("L'", 10), ("L2", 11)],
        [("B", 12), ("B'", 13), ("B2", 14)], [("D", 15), ("D'", 16), ("D2", 17)],
    ]
    start_x, start_y = move_panel_x + 15, move_panel_y + 50
    gap_x, gap_y = 60, 42
    for row_idx, group in enumerate(move_groups):
        for col_idx, (label, act) in enumerate(group):
            def make_cb(a=act):
                def cb():
                    if not is_thinking: env.step(a)
                return cb
            buttons.append(
                Button(start_x + col_idx * gap_x, start_y + row_idx * gap_y, 55, 35, label, make_cb(), "normal"))

    ctrl_panel_x, ctrl_panel_y = 20, 450
    ctrl_panel_w, ctrl_panel_h = 200, 280

    input_w = 80
    input_x = ctrl_panel_x + (ctrl_panel_w - input_w) // 2
    input_scramble = InputBox(input_x, ctrl_panel_y + 60, input_w, 35, "5", "Scramble Length:")

    slider_margin = 15
    slider_x = ctrl_panel_x + slider_margin
    slider_w = ctrl_panel_w - 2 * slider_margin
    speed_slider = Slider(slider_x, ctrl_panel_y + 130, slider_w, 50, 1000, 400, "Speed (ms)")

    btn_y1 = ctrl_panel_y + 160
    btn_w = (ctrl_panel_w - 30) // 2
    buttons.append(Button(ctrl_panel_x + 10, btn_y1, btn_w, 40, "Scramble", do_scramble, "warning"))
    buttons.append(Button(ctrl_panel_x + 20 + btn_w, btn_y1, btn_w, 40, "Reset", do_reset, "normal"))

    btn_y2 = btn_y1 + 55
    buttons.append(Button(ctrl_panel_x + 10, btn_y2, btn_w, 40, "Solve", do_solve, "success"))
    buttons.append(Button(ctrl_panel_x + 20 + btn_w, btn_y2, btn_w, 40, "Stop", do_stop, "danger"))

    # Game loop
    running = True
    while running:
        CLOCK.tick(60)
        now = pygame.time.get_ticks()

        for event in pygame.event.get():
            if event.type == pygame.QUIT: running = False
            if is_thinking: continue

            if event.type == pygame.KEYDOWN:
                mods = pygame.key.get_mods()
                shift = mods & pygame.KMOD_SHIFT
                ctrl = mods & pygame.KMOD_CTRL
                k2f = {pygame.K_u: 0, pygame.K_r: 3, pygame.K_f: 6, pygame.K_l: 9, pygame.K_b: 12, pygame.K_d: 15}
                if event.key in k2f:
                    base = k2f[event.key]
                    if ctrl: env.step(base + 2)
                    elif shift: env.step(base + 1)
                    else: env.step(base)
                elif event.key == pygame.K_SPACE: do_scramble()
                elif event.key == pygame.K_ESCAPE: do_reset()
                elif event.key == pygame.K_s and not shift: do_solve()
                elif event.key == pygame.K_x: do_stop()
                elif event.key == pygame.K_q: running = False

            input_scramble.handle_event(event)
            speed_slider.handle_event(event)
            for btn in buttons:
                btn.enabled = not is_thinking
                btn.handle_event(event)

        if play_solve and solve_moves and now >= next_move_time:
            act = solve_moves.pop(0)
            env.step(act)
            next_move_time = now + speed_slider.value
        if play_solve and not solve_moves: play_solve = False

        SCREEN.fill(BG_COLOR)

        title = FONT_TITLE.render("Rubik's Cube 2x2 - EGCAN Solver", True, TEXT_COLOR)
        SCREEN.blit(title, (WIDTH // 2 - title.get_width() // 2 + 80, 10))

        if model_loaded:
            status = FONT_SMALL.render("● Model Loaded", True, (0, 230, 118))
        else:
            status = FONT_SMALL.render("● No Model", True, (255, 118, 117))
        SCREEN.blit(status, (WIDTH - 150, 15))

        draw_panel(SCREEN, move_panel_x, move_panel_y, move_panel_w, move_panel_h, "Moves (18)")
        draw_panel(SCREEN, ctrl_panel_x, ctrl_panel_y, ctrl_panel_w, ctrl_panel_h, "Controls")

        input_scramble.draw(SCREEN, panel_x=ctrl_panel_x, panel_w=ctrl_panel_w)
        speed_slider.draw(SCREEN, panel_x=ctrl_panel_x, panel_w=ctrl_panel_w)

        for btn in buttons: btn.draw(SCREEN)
        draw_cube(SCREEN, env)

        moves_remaining = len(solve_moves)
        draw_status_panel(SCREEN, env, play_solve, is_thinking, solve_formula, move_count, moves_remaining, current_scramble)

        pygame.display.flip()

    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()
