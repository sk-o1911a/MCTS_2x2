import pygame
import sys
import torch
import numpy as np
import threading

# Import từ Env (Chỉ dùng các hàm 9 action và core)
from Rubik2x2Env import (
    Rubik2x2Env,
    solved_cube,
    encode_onehot,
    is_solved,
    apply_move_idx
)

# Import module Normalize và Model
from Normalize import normalize_dlb
from Onnx_Model import RubikONNXModel
from MCTS_Core import MCTS
from Action_MCTS import pick_action_from_mcts

pygame.init()

# ─────────────────────────────────────────────
# 18 MOVES LOGIC (Dành riêng cho PyGame Manual)
# ─────────────────────────────────────────────
U_face, R_face, F_face, D_face, L_face, B_face = 0, 1, 2, 3, 4, 5

MOVE_NAMES_18 = [
    "U", "U'", "U2", "R", "R'", "R2", "F", "F'", "F2",
    "L", "L'", "L2", "B", "B'", "B2", "D", "D'", "D2"
]
MOVE_NAMES_9 = ["U", "U'", "U2", "R", "R'", "R2", "F", "F'", "F2"]

def apply_manual_move(cube, move_idx):
    """
    Xử lý đủ 18 actions cho người dùng. 
    Từ 0-8 (U, R, F) sẽ gọi C engine của numba để chạy siêu tốc.
    Từ 9-17 (L, B, D) tự xử lý bằng numpy slicing.
    """
    if move_idx < 9:
        return apply_move_idx(cube, move_idx)
        
    c = np.copy(cube)
    # L (9, 10, 11)
    if move_idx == 9: 
        c[L_face] = np.rot90(c[L_face], -1)
        tu, td, tb, tf = c[U_face][:,0].copy(), c[D_face][:,0].copy(), c[B_face][:,1].copy(), c[F_face][:,0].copy()
        c[F_face][:,0]=tu; c[B_face][:,1]=td[::-1]; c[U_face][:,0]=tb[::-1]; c[D_face][:,0]=tf
    elif move_idx == 10: 
        c[L_face] = np.rot90(c[L_face], 1)
        tu, td, tb, tf = c[U_face][:,0].copy(), c[D_face][:,0].copy(), c[B_face][:,1].copy(), c[F_face][:,0].copy()
        c[F_face][:,0]=td; c[B_face][:,1]=tu[::-1]; c[U_face][:,0]=tf; c[D_face][:,0]=tb[::-1]
    elif move_idx == 11: 
        c[L_face] = np.rot90(c[L_face], 2)
        tu, td, tb, tf = c[U_face][:,0].copy(), c[D_face][:,0].copy(), c[B_face][:,1].copy(), c[F_face][:,0].copy()
        c[U_face][:,0]=td; c[D_face][:,0]=tu; c[F_face][:,0]=tb[::-1]; c[B_face][:,1]=tf[::-1]
        
    # B (12, 13, 14)
    elif move_idx == 12: 
        c[B_face] = np.rot90(c[B_face], -1)
        tr, tl, tu, td = c[R_face][:,1].copy(), c[L_face][:,0].copy(), c[U_face][0,:].copy(), c[D_face][1,:].copy()
        c[U_face][0,:]=tr; c[D_face][1,:]=tl; c[L_face][:,0]=tu[::-1]; c[R_face][:,1]=td[::-1]
    elif move_idx == 13: 
        c[B_face] = np.rot90(c[B_face], 1)
        tr, tl, tu, td = c[R_face][:,1].copy(), c[L_face][:,0].copy(), c[U_face][0,:].copy(), c[D_face][1,:].copy()
        c[U_face][0,:]=tl[::-1]; c[D_face][1,:]=tr[::-1]; c[L_face][:,0]=td; c[R_face][:,1]=tu
    elif move_idx == 14: 
        c[B_face] = np.rot90(c[B_face], 2)
        tr, tl, tu, td = c[R_face][:,1].copy(), c[L_face][:,0].copy(), c[U_face][0,:].copy(), c[D_face][1,:].copy()
        c[U_face][0,:]=td[::-1]; c[D_face][1,:]=tu[::-1]; c[L_face][:,0]=tr[::-1]; c[R_face][:,1]=tl[::-1]

    # D (15, 16, 17)
    elif move_idx == 15: 
        c[D_face] = np.rot90(c[D_face], -1)
        tf, tb, tl, tr = c[F_face][1,:].copy(), c[B_face][1,:].copy(), c[L_face][1,:].copy(), c[R_face][1,:].copy()
        c[F_face][1,:]=tl; c[L_face][1,:]=tb; c[B_face][1,:]=tr; c[R_face][1,:]=tf
    elif move_idx == 16: 
        c[D_face] = np.rot90(c[D_face], 1)
        tf, tb, tl, tr = c[F_face][1,:].copy(), c[B_face][1,:].copy(), c[L_face][1,:].copy(), c[R_face][1,:].copy()
        c[F_face][1,:]=tr; c[R_face][1,:]=tb; c[B_face][1,:]=tl; c[L_face][1,:]=tf
    elif move_idx == 17: 
        c[D_face] = np.rot90(c[D_face], 2)
        tf, tb, tl, tr = c[F_face][1,:].copy(), c[B_face][1,:].copy(), c[L_face][1,:].copy(), c[R_face][1,:].copy()
        c[F_face][1,:]=tb; c[B_face][1,:]=tf; c[L_face][1,:]=tr; c[R_face][1,:]=tl
    
    return c


# ─────────────────────────────────────────────
# Window & UI config
# ─────────────────────────────────────────────
WIDTH, HEIGHT = 1250, 850
SCREEN = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Rubik's Cube 2x2 - ONNX Solver (Hybrid 18/9 Actions)")

FONT       = pygame.font.SysFont("consolas", 18)
FONT_SMALL = pygame.font.SysFont("consolas", 14)
FONT_LARGE = pygame.font.SysFont("consolas", 26, bold=True)
FONT_TITLE = pygame.font.SysFont("consolas", 32, bold=True)
CLOCK      = pygame.time.Clock()

BG_COLOR     = (45, 52, 54)
PANEL_COLOR  = (30, 39, 46)
PANEL_BORDER = (99, 110, 114)

CUBE_COLORS = {
    0: (255, 255, 255), 1: (255, 140, 0),  2: (0, 180, 0),
    3: (255, 220, 0),   4: (0, 100, 255),  5: (220, 20, 20),
}
BTN_COLORS = {
    "normal":   (99, 110, 114),  "hover":    (130, 140, 145),
    "active":   (0, 184, 148),   "danger":   (214, 48, 49),
    "warning":  (253, 203, 110), "success":  (0, 184, 148),
    "disabled": (60, 60, 60),    "extra":    (108, 92, 231),
}
TEXT_COLOR = (255, 255, 255)
TEXT_DARK  = (45, 52, 54)

TILE = 45; MARGIN = 4
CUBE_OFFSET_X = 150; CUBE_OFFSET_Y = 100; FACE_GAP_VERTICAL = 35

FACE_POS = {
    "U": (WIDTH//2 - 1.5*TILE + CUBE_OFFSET_X, CUBE_OFFSET_Y),
    "L": (WIDTH//2 - 4.5*TILE - 40 + CUBE_OFFSET_X, CUBE_OFFSET_Y + 3*TILE + FACE_GAP_VERTICAL),
    "F": (WIDTH//2 - 1.5*TILE + CUBE_OFFSET_X,      CUBE_OFFSET_Y + 3*TILE + FACE_GAP_VERTICAL),
    "R": (WIDTH//2 + 1.5*TILE + 40 + CUBE_OFFSET_X, CUBE_OFFSET_Y + 3*TILE + FACE_GAP_VERTICAL),
    "B": (WIDTH//2 + 4.5*TILE + 80 + CUBE_OFFSET_X, CUBE_OFFSET_Y + 3*TILE + FACE_GAP_VERTICAL),
    "D": (WIDTH//2 - 1.5*TILE + CUBE_OFFSET_X,      CUBE_OFFSET_Y + 6*TILE + 2*FACE_GAP_VERTICAL),
}
FACE_LABEL_COLORS = {"U": (200,200,200), "R": (255,160,50), "F": (50,200,50), "D": (255,230,50),  "L": (80,130,255), "B": (255,80,80)}


# ─────────────────────────────────────────────
# UI Classes
# ─────────────────────────────────────────────
class Button:
    def __init__(self, x, y, w, h, text, callback=None, color="normal", font=None):
        self.rect=pygame.Rect(x,y,w,h); self.text=text; self.callback=callback
        self.color_key=color; self.font=font or FONT; self.hover=False; self.enabled=True
    def draw(self, surface):
        col = BTN_COLORS["disabled"] if not self.enabled else (BTN_COLORS["hover"] if self.hover else BTN_COLORS.get(self.color_key, BTN_COLORS["normal"]))
        tc = (100,100,100) if not self.enabled else (TEXT_DARK if self.color_key == "warning" and not self.hover else TEXT_COLOR)
        pygame.draw.rect(surface, col, self.rect, border_radius=8)
        pygame.draw.rect(surface, (200,200,200), self.rect, 2, border_radius=8)
        t = self.font.render(self.text, True, tc); surface.blit(t, t.get_rect(center=self.rect.center))
    def handle_event(self, event):
        if not self.enabled: return False
        if event.type == pygame.MOUSEMOTION: self.hover = self.rect.collidepoint(event.pos)
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and self.rect.collidepoint(event.pos) and self.callback:
            self.callback(); return True
        return False

class InputBox:
    def __init__(self, x, y, w, h, text="", label=""):
        self.rect=pygame.Rect(x,y,w,h); self.text=text; self.label=label; self.active=False
    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN: self.active = self.rect.collidepoint(event.pos)
        elif event.type == pygame.KEYDOWN and self.active:
            if event.key == pygame.K_RETURN: self.active = False
            elif event.key == pygame.K_BACKSPACE: self.text = self.text[:-1]
            elif event.unicode.isdigit() and len(self.text) < 3: self.text += event.unicode
    def draw(self, surface, panel_x=0, panel_w=0):
        if self.label:
            lbl = FONT_SMALL.render(self.label, True, TEXT_COLOR)
            surface.blit(lbl, (panel_x + (panel_w - lbl.get_width())//2 if panel_w > 0 else self.rect.x, self.rect.y - 22))
        pygame.draw.rect(surface, (255,255,200) if self.active else (255,255,255), self.rect, border_radius=5)
        pygame.draw.rect(surface, (0,184,148) if self.active else (100,100,100),  self.rect, 2, border_radius=5)
        t = FONT.render(self.text, True, TEXT_DARK); surface.blit(t, t.get_rect(center=self.rect.center))
    def get_value(self, default=5):
        try: return max(1, min(int(self.text), 50))
        except: return default

class Slider:
    def __init__(self, x, y, w, min_val, max_val, initial, label=""):
        self.rect=pygame.Rect(x,y,w,20); self.min_val=min_val; self.max_val=max_val; self.value=initial; self.label=label; self.dragging=False
    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and self.rect.collidepoint(event.pos): self.dragging=True; self._upd(event.pos[0])
        elif event.type == pygame.MOUSEBUTTONUP: self.dragging=False
        elif event.type == pygame.MOUSEMOTION and self.dragging: self._upd(event.pos[0])
    def _upd(self, mx):
        self.value = int(self.min_val + max(0,min(1,(mx-self.rect.x)/self.rect.width))*(self.max_val-self.min_val))
    def draw(self, surface, panel_x=0, panel_w=0):
        if self.label:
            lbl = FONT_SMALL.render(f"{self.label}: {self.value}", True, TEXT_COLOR)
            surface.blit(lbl, (panel_x+(panel_w-lbl.get_width())//2 if panel_w>0 else self.rect.x, self.rect.y-22))
        pygame.draw.rect(surface, (80,80,80), self.rect, border_radius=10)
        fw = int(self.rect.width*(self.value-self.min_val)/(self.max_val-self.min_val))
        pygame.draw.rect(surface, (0,184,148), pygame.Rect(self.rect.x,self.rect.y,fw,self.rect.height), border_radius=10)
        pygame.draw.circle(surface, (255,255,255), (self.rect.x+fw, self.rect.centery), 12)
        pygame.draw.circle(surface, (0,184,148),   (self.rect.x+fw, self.rect.centery), 8)


# ─────────────────────────────────────────────
# Draw Helpers
# ─────────────────────────────────────────────
def draw_face(surface, cube, face_idx, face_name):
    ox, oy = FACE_POS[face_name]; face = cube[face_idx]
    for r in range(2):
        for c in range(2):
            color = CUBE_COLORS.get(int(face[r,c]), (128,128,128))
            x = ox + c*(TILE+MARGIN); y = oy + r*(TILE+MARGIN)
            pygame.draw.rect(surface,(20,20,20),(x+3,y+3,TILE,TILE),border_radius=5)
            pygame.draw.rect(surface, color,    (x,y,TILE,TILE),    border_radius=5)
            pygame.draw.rect(surface,(30,30,30),(x,y,TILE,TILE),2,  border_radius=5)
    lbl = FONT.render(face_name, True, FACE_LABEL_COLORS.get(face_name, TEXT_COLOR))
    surface.blit(lbl, (ox+(2*TILE+MARGIN)//2-lbl.get_width()//2, oy-25))

def draw_cube(surface, cube):
    draw_face(surface, cube, 0,"U"); draw_face(surface, cube, 4,"L"); draw_face(surface, cube, 2,"F")
    draw_face(surface, cube, 1,"R"); draw_face(surface, cube, 5,"B"); draw_face(surface, cube, 3,"D")

def draw_panel(surface, x, y, w, h, title=""):
    r = pygame.Rect(x,y,w,h)
    pygame.draw.rect(surface, PANEL_COLOR,  r, border_radius=10)
    pygame.draw.rect(surface, PANEL_BORDER, r, 2, border_radius=10)
    if title:
        ts = FONT.render(title, True, TEXT_COLOR)
        surface.blit(ts, (x+(w-ts.get_width())//2, y+10))
        pygame.draw.line(surface, PANEL_BORDER, (x+10,y+35),(x+w-10,y+35),1)
    return y+45 if title else y+10

def draw_status_panel(surface, cube, manual_steps, play_solve, is_thinking, formula, move_count, moves_remaining, scramble_text):
    px,py = 240, HEIGHT-180; pw,ph = WIDTH-260, 160; cy = draw_panel(surface,px,py,pw,ph,"Status"); cx = px+pw//2
    st, sc = ("AI is thinking...", (253,203,110)) if is_thinking else (("SOLVED!", (0,230,118)) if is_solved(cube) else ("Not Solved", (255,118,117)))
    ss = FONT_LARGE.render(st, True, sc); surface.blit(ss, ss.get_rect(center=(cx,cy))); iy = cy+35
    if scramble_text: sl = FONT_SMALL.render(f"Scramble: {scramble_text}", True, (255,160,122)); surface.blit(sl, sl.get_rect(center=(cx,iy))); iy+=20
    sv = FONT.render(f"Manual Steps: {manual_steps}", True, (200,200,200)); surface.blit(sv, sv.get_rect(center=(cx,iy)))
    if play_solve: av = FONT.render(f"⟳ Playing Solution... ({moves_remaining} left)", True, (116,185,255)); surface.blit(av, av.get_rect(center=(cx,iy+25)))
    fy = iy+45
    if formula and not is_thinking:
        surface.blit(FONT_SMALL.render("Solution (9-Actions Core):", True,(150,150,150)),(px+20,fy))
        mw = pw-120; words=formula.split(); lines=[]; cur=""
        for w in words:
            test=cur+" "+w if cur else w
            if FONT_SMALL.size(test)[0]<mw: cur=test
            else: lines.append(cur); cur=w
        if cur: lines.append(cur)
        for i,line in enumerate(lines[:2]): surface.blit(FONT_SMALL.render(line,True,(129,236,236)),(px+100,fy+i*18))
        if len(lines)>2: surface.blit(FONT_SMALL.render("...",True,(150,150,150)),(px+100,fy+36))


# ─────────────────────────────────────────────
# MCTS Solver (Chỉ dùng 9 actions chuẩn)
# ─────────────────────────────────────────────
def solve_with_mcts(cube, model, device, num_simulations=800, max_steps=30):
    temp_env = Rubik2x2Env(scramble_len=1, max_steps=max_steps, use_action_mask=True)
    temp_env.cube = cube.copy() # Đã được normalize ở ngoài
    temp_env.steps = 0
    temp_env._last_face = -1

    obs = encode_onehot(temp_env.cube)
    action_mask = temp_env._legal_action_mask()
    
    # Ép MCTS chạy với 9 actions
    mcts = MCTS(model=model, num_actions=9, num_simulations=num_simulations, device=device)

    actions, names = [], []
    for _ in range(max_steps):
        if is_solved(temp_env.cube): break
        vc, _  = mcts.run(temp_env.cube, obs, action_mask)
        act = pick_action_from_mcts(vc, mode="greedy")
        
        obs, _, terminated, _, info = temp_env.step(act)
        action_mask = info.get("action_mask", None)
        actions.append(act)
        names.append(MOVE_NAMES_9[act])
        if terminated: break

    return actions, " ".join(names)


# ─────────────────────────────────────────────
# Main Application Loop
# ─────────────────────────────────────────────
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[PyGame] Using device: {device}")
    
    model_loaded = False; model = None
    try:
        model = RubikONNXModel("rubik2x2.onnx", device=device)
        model_loaded = True
        print("[PyGame] Loaded rubik2x2.onnx successfully!")
    except Exception as e:
        print(f"[PyGame] Error loading ONNX: {e}")

    # Biến trạng thái toàn cục
    cube             = solved_cube()
    manual_steps     = 0
    solve_formula    = ""
    current_scramble = ""
    solve_moves      = []   
    play_solve       = False
    next_move_time   = 0
    move_count       = 0
    is_thinking      = False

    def apply_user_move(move_idx):
        """Hàm kích hoạt khi người dùng tự bấm nút hoặc gõ phím"""
        nonlocal cube, manual_steps
        cube = apply_manual_move(cube, move_idx)
        manual_steps += 1

    def run_solver_logic():
        nonlocal cube, solve_moves, solve_formula, play_solve, move_count, is_thinking, next_move_time
        try:
            # 1. Chuẩn hóa góc DBL
            normalized_cube = normalize_dlb(cube.copy())
            
            # Cập nhật trực tiếp lên màn hình để người dùng thấy thao tác lật khối Rubik
            cube = normalized_cube.copy() 
            
            # 2. Giải bằng 9 actions
            acts, formula = solve_with_mcts(cube, model, device, num_simulations=400, max_steps=30)
            
            solve_moves   = acts
            solve_formula = formula
            move_count    = len(acts)
            
            if move_count > 0:
                play_solve     = True
                next_move_time = pygame.time.get_ticks() + 500
            else:
                solve_formula = "Failed / Already Solved"
        except Exception as e:
            solve_formula = f"Error: {e}"; print(f"Solver Error: {e}")
        finally:
            is_thinking = False

    def do_solve():
        nonlocal solve_formula, is_thinking
        if is_thinking: return
        if not model_loaded or model is None: solve_formula = "Model not loaded!"; return
        if is_solved(cube): solve_formula = "Already solved!"; return
        
        solve_formula = "Normalizing & Thinking..."
        is_thinking = True
        t = threading.Thread(target=run_solver_logic); t.daemon=True; t.start()

    def do_scramble():
        nonlocal cube, manual_steps, solve_formula, solve_moves, play_solve, move_count, current_scramble
        if is_thinking: return
        cube = solved_cube(); manual_steps = 0
        k = input_scramble.get_value(5); names = []; last_face = -1
        
        for _ in range(k):
            while True:
                idx = np.random.randint(0, 18) # Xáo trộn ngẫu nhiên cả 18 actions
                face = idx // 3
                if face != last_face: break
            cube = apply_manual_move(cube, idx); last_face = face
            names.append(MOVE_NAMES_18[idx])
            
        current_scramble = " ".join(names)
        solve_formula, solve_moves, play_solve, move_count = "", [], False, 0

    def do_reset():
        nonlocal cube, manual_steps, solve_formula, solve_moves, play_solve, move_count, current_scramble
        if is_thinking: return
        cube = solved_cube(); manual_steps = 0; current_scramble = ""
        solve_formula, solve_moves, play_solve, move_count = "", [], False, 0

    def do_stop():
        nonlocal play_solve, solve_moves
        if is_thinking: return
        play_solve = False; solve_moves = []

    # ── Xây dựng Giao diện UI ──
    buttons = []
    move_panel_x, move_panel_y = 20, 50
    move_panel_w, move_panel_h = 200, 430

    move_groups = [
        [("U", 0),  ("U'", 1),  ("U2", 2)],
        [("R", 3),  ("R'", 4),  ("R2", 5)],
        [("F", 6),  ("F'", 7),  ("F2", 8)],
        [("L", 9),  ("L'",10),  ("L2",11)],
        [("B",12),  ("B'",13),  ("B2",14)],
        [("D",15),  ("D'",16),  ("D2",17)],
    ]
    sx, sy = move_panel_x+15, move_panel_y+50; gx, gy = 60, 42

    for ri, group in enumerate(move_groups):
        for ci, (label, act) in enumerate(group):
            bcol = "normal" if act < 9 else "extra"
            def make_cb(a=act):
                def cb():
                    if not is_thinking: apply_user_move(a)
                return cb
            buttons.append(Button(sx+ci*gx, sy+ri*gy, 55, 35, label, make_cb(), bcol))

    ctrl_panel_x, ctrl_panel_y = 20, 500; ctrl_panel_w, ctrl_panel_h = 200, 270
    input_scramble = InputBox(ctrl_panel_x+(ctrl_panel_w-80)//2, ctrl_panel_y+60, 80, 35, "5", "Scramble Length:")
    speed_slider = Slider(ctrl_panel_x+15, ctrl_panel_y+130, ctrl_panel_w-30, 50, 1000, 400, "Speed (ms)")

    by1 = ctrl_panel_y+160; bw = (ctrl_panel_w-30)//2
    buttons += [
        Button(ctrl_panel_x+10,       by1, bw, 40, "Scramble", do_scramble, "warning"),
        Button(ctrl_panel_x+20+bw,    by1, bw, 40, "Reset",    do_reset,    "normal"),
        Button(ctrl_panel_x+10,       by1+55, bw, 40, "Solve", do_solve,    "success"),
        Button(ctrl_panel_x+20+bw,    by1+55, bw, 40, "Stop",  do_stop,     "danger"),
    ]

    # ── Vòng lặp PyGame ──
    running = True
    while running:
        CLOCK.tick(60); now = pygame.time.get_ticks()

        for event in pygame.event.get():
            if event.type == pygame.QUIT: running = False
            if is_thinking: continue

            if event.type == pygame.KEYDOWN:
                mods=pygame.key.get_mods(); shift=mods&pygame.KMOD_SHIFT; ctrl=mods&pygame.KMOD_CTRL
                k2b = {
                    pygame.K_u:0, pygame.K_r:3, pygame.K_f:6,
                    pygame.K_l:9, pygame.K_b:12,pygame.K_d:15,
                }
                if event.key in k2b:
                    base = k2b[event.key]
                    if ctrl:     apply_user_move(base+2)
                    elif shift:  apply_user_move(base+1)
                    else:        apply_user_move(base)
                elif event.key == pygame.K_SPACE:               do_scramble()
                elif event.key == pygame.K_ESCAPE:              do_reset()
                elif event.key == pygame.K_s and not shift:     do_solve()
                elif event.key == pygame.K_x:                   do_stop()
                elif event.key == pygame.K_q:                   running=False

            input_scramble.handle_event(event)
            speed_slider.handle_event(event)
            for btn in buttons:
                btn.enabled = not is_thinking
                btn.handle_event(event)

        # Phát animation AI tự động giải (Chỉ dùng 9 action 0-8)
        if play_solve and solve_moves and now >= next_move_time:
            act = solve_moves.pop(0)
            cube = apply_manual_move(cube, act)
            manual_steps += 1
            next_move_time = now + speed_slider.value
            
        if play_solve and not solve_moves:
            play_solve = False

        # Render Giao diện
        SCREEN.fill(BG_COLOR)
        title = FONT_TITLE.render("Rubik's Cube 2x2 - ONNX Solver", True, TEXT_COLOR)
        SCREEN.blit(title, (WIDTH//2-title.get_width()//2+80, 10))
        dot = FONT_SMALL.render("Model Loaded" if model_loaded else "No Model", True, (0,230,118) if model_loaded else (255,118,117))
        SCREEN.blit(dot, (WIDTH-150, 15))

        draw_panel(SCREEN, move_panel_x, move_panel_y, move_panel_w, move_panel_h, "Moves (18)")
        draw_panel(SCREEN, ctrl_panel_x, ctrl_panel_y, ctrl_panel_w, ctrl_panel_h, "Controls")

        ly = move_panel_y + move_panel_h - 28
        SCREEN.blit(FONT_SMALL.render("Purple moves: Manual only", True, (108, 92, 231)), (move_panel_x+10, ly))

        input_scramble.draw(SCREEN, panel_x=ctrl_panel_x, panel_w=ctrl_panel_w)
        speed_slider.draw(SCREEN,   panel_x=ctrl_panel_x, panel_w=ctrl_panel_w)
        for btn in buttons: btn.draw(SCREEN)

        draw_cube(SCREEN, cube)
        draw_status_panel(SCREEN, cube, manual_steps, play_solve, is_thinking, solve_formula, move_count, len(solve_moves), current_scramble)

        pygame.display.flip()

    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()
