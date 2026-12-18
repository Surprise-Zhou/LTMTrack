# ===== confidence fusion state =====
self.ema_score = 0.0
self.ema_entropy = 0.0
self.conf_initialized = False

# ===== hyper-parameters =====
self.beta = 0.9        # EMA smooth
self.alpha = 5.0       # sigmoid sharpness
self.lambda_e = 0.4    # entropy weight
import torch
import math

def score_map_entropy(score_map: torch.Tensor):
    """
    score_map: [H, W] or [1, H, W]
    """
    p = score_map.float()
    p = p / (p.sum() + 1e-6)
    entropy = -(p * torch.log(p + 1e-6)).sum()
    return entropy


def sigmoid_conf(x, alpha):
    return 1.0 / (1.0 + math.exp(-alpha * x))




# ================= FocusTrack prediction =================
pred_score_map = pred_score_map.squeeze()  # [H, W]
best_score = pred_score_map.max().item()

# ---------------- entropy ----------------
entropy = score_map_entropy(pred_score_map).item()

# ---------------- EMA update ----------------
if not self.conf_initialized:
    self.ema_score = best_score
    self.ema_entropy = entropy
    self.conf_initialized = True
else:
    self.ema_score = self.beta * self.ema_score + (1 - self.beta) * best_score
    self.ema_entropy = self.beta * self.ema_entropy + (1 - self.beta) * entropy

# ---------------- tracker reliability ----------------
r_score = sigmoid_conf(best_score - self.ema_score, self.alpha)
r_entropy = math.exp(-entropy)

r_track = (1 - self.lambda_e) * r_score + self.lambda_e * r_entropy
r_track = max(0.0, min(1.0, r_track))

# ================= YOLO detection =================
results = self.yolo.predict(source=image, conf=0.05)
best_det = None
best_conf = 0.0

for result in results:
    for pred in result.boxes:
        conf = pred.conf.item()
        if conf > best_conf:
            best_conf = conf
            x1, y1, x2, y2 = map(float, pred.xyxy[0])
            best_det = [x1, y1, x2, y2]

# ---------------- YOLO reliability ----------------
if best_det is not None:
    r_yolo = sigmoid_conf(best_conf - 0.5, self.alpha)
else:
    r_yolo = 0.0

# ================= soft fusion =================
tx, ty, tw, th = self.state  # FocusTrack box (x, y, w, h)

if best_det is not None:
    x1, y1, x2, y2 = best_det
    dy = [x1, y1, x2 - x1, y2 - y1]

    denom = r_track + r_yolo + 1e-6
    w_track = r_track / denom
    w_yolo = r_yolo / denom

    fused_box = [
        w_track * tx + w_yolo * dy[0],
        w_track * ty + w_yolo * dy[1],
        w_track * tw + w_yolo * dy[2],
        w_track * th + w_yolo * dy[3],
    ]
    self.state = fused_box
else:
    # no detection, rely on tracker
    self.state = [tx, ty, tw, th]

# ================= debug (optional) =================
print(f"[Fusion] r_track={r_track:.3f}, r_yolo={r_yolo:.3f}, entropy={entropy:.3f}")
