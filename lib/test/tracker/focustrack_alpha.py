import math

from lib.models.focustrack import build_focustrack
from lib.test.tracker.basetracker import BaseTracker
import torch
import torch.nn.functional as F

from lib.test.tracker.vis_utils import gen_visualization
from lib.test.utils.hann import hann2d
from lib.train.data.processing_utils import sample_target, transform_image_to_crop
# for debug
import cv2
import os
import numpy as np

from lib.test.tracker.data_utils import Preprocessor
from lib.utils.box_ops import clip_box
from lib.utils.ce_utils import generate_mask_cond
from lib.train.data.grid_generator import unwarp_bboxes, unwarp_bboxes_batch, QPGrid
from lib.utils.box_ops import box_cxcywh_to_xywh
from lib.test.tracker.vis_utils import vis_attn_maps, vis_feature_maps, vis_attn_distance
import sys
sys.path.append('/media/ckc/nvmek/ubuntu18/ELGLT')
sys.path.append('/media/ckc/nvmek/ubuntu18/ELGLT/ultralytics_main_04uav')
from ultralytics_main_04uav.ultralytics import YOLO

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


class FocusTrack(BaseTracker):
    def __init__(self, params, dataset_name):
        super(FocusTrack, self).__init__(params)
        network = build_focustrack(params.cfg, training=False)
        network.load_state_dict(torch.load(self.params.checkpoint, map_location='cpu')['net'], strict=True)
        self.cfg = params.cfg
        self.network = network.cuda()
        self.network.eval()
        self.preprocessor = Preprocessor()
        self.state = None
        self.feat_sz = self.cfg.TEST.SEARCH.SIZE // self.cfg.MODEL.BACKBONE.STRIDE
        self.output_window = hann2d(torch.tensor([self.feat_sz, self.feat_sz]).long(), 
                                     centered=True).cuda()
        
        self.use_grid = self.cfg.TEST.SEARCH.USE_GRID
        if self.use_grid:
            loss_dict = dict()
            for loss_name, loss_weight in zip(self.cfg.TEST.SEARCH.GRID.GENERATOR.LOSS.NAMES, self.cfg.TEST.SEARCH.GRID.GENERATOR.LOSS.WEIGHTS):
                loss_dict[loss_name] = loss_weight
            self.search_grid_generator = QPGrid(
                amplitude_scale=1,
                bandwidth_scale=self.cfg.TEST.SEARCH.GRID.GENERATOR.BANDWIDTH_SCALE,
                grid_type='qp',
                zoom_factor=self.cfg.TEST.SEARCH.GRID.GENERATOR.ZOOM_FACTOR,
                loss_dict=loss_dict,
                grid_shape=self.params.cfg.TEST.SEARCH.GRID.SHAPE
            )
            self.out_shape = (self.params.cfg.TEST.SEARCH.SIZE, self.params.cfg.TEST.SEARCH.SIZE)

        # for debug
        params.debug =False
        self.debug = params.debug
        self.use_visdom = params.debug
        self.frame_id = 0
        if self.debug:
            if not self.use_visdom:
                self.save_dir = "debug"
                if not os.path.exists(self.save_dir):
                    os.makedirs(self.save_dir)
            else:
                # self.add_hook()
                self._init_visdom(None, 1)
        # for save boxes from all queries
        self.save_all_boxes = params.save_all_boxes
        self.z_dict1 = {}
        self.base_factor = self.params.search_factor
        self.search_factor = self.params.search_factor
        self.flag = 1
        self.use_hann=True

        self.yolo = YOLO(
            '/media/ckc/nvmek/ubuntu18/ELGLT/20251226best.pt')
        # ===== confidence fusion state =====
        self.ema_score = 0.0
        self.ema_entropy = 0.0
        self.conf_initialized = False

        # ===== hyper-parameters =====
        self.beta = 0.9  # EMA smooth
        self.alpha = 5.0  # sigmoid sharpness
        self.lambda_e = 0.4  # entropy weight

    def initialize(self, image, info: dict):
        # forward the template once
        z_patch_arr, resize_factor, z_amask_arr = sample_target(image, info['init_bbox'], self.params.template_factor,
                                                    output_sz=self.params.template_size)
        self.z_patch_arr = z_patch_arr
        template = self.preprocessor.process(z_patch_arr, z_amask_arr)
        with torch.no_grad():
            self.z_dict1 = template

        self.box_mask_z = None

        # save states
        self.init_box = info['init_bbox']
        self.state = info['init_bbox']
        self.former_box = info['init_bbox']
        self.frame_id = 0
        if self.save_all_boxes:
            '''save all predicted boxes'''
            all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
            return {"all_boxes": all_boxes_save}
                
        # 计算 max_search_region
        self.W, self.H = image.shape[1], image.shape[0]
        
        self.max_search_area_factor = self.cfg.TEST.MAX_SEARCH_FACTOR
        self.step = self.cfg.TEST.ENLARGE_STEP
        self.T_logits = self.cfg.TEST.T_LOGITS
        self.T_score = self.cfg.TEST.T_SCORE
        
        
    def track(self, image, info: dict = None,beta=0.9,alpha=5.0,lambda_e=0.1):
        H, W, _ = image.shape
        W_H = np.array([W, H])
        self.frame_id += 1
        self.former_box = self.state
        
        if not self.use_grid:
            x_patch_arr, resize_factor, x_amask_arr = sample_target(image, self.state, self.search_factor,
                                                                    output_sz=self.params.search_size)  # (x1, y1, w, h)
        else:
            x_patch_arr, x_amask_arr, resize_factor = sample_target(image, self.state, self.search_factor)  # (x1, y1, w, h)
            
            img_shape_ori = x_patch_arr.shape
            img_metas = [
                {'pad_shape': img_shape_ori}
            ]
            img_tensor = torch.tensor(x_patch_arr, dtype=torch.float32).permute(2,0,1)[None,...]
            x_patch_h, x_patch_w, _ = img_shape_ori
            saliency_box = torch.tensor(self.state, dtype=torch.float32)
            saliency_box[0] = x_patch_w / 2 - saliency_box[2] / 2
            saliency_box[1] = x_patch_h / 2 - saliency_box[3] / 2

            grid, saliency = self.search_grid_generator.forward(img_tensor.cuda(), img_metas, saliency_box[None,None,:].cuda(), self.out_shape, jitter=0, mode='center')
            x_patch_arr = F.grid_sample(img_tensor.cuda(), grid, align_corners=True)
            x_patch_arr = x_patch_arr.cpu()[0].permute(1,2,0).numpy()    # (256, 256, 3)
        
        
        search = self.preprocessor.process(x_patch_arr, x_amask_arr)   # 经过reshape的search
    
        with torch.no_grad():
            x_dict = search
            out_dict = self.network.forward(template=self.z_dict1.tensors, search=x_dict.tensors, training=False)
        
        # add hann windows
        pred_score_map = out_dict['score_map']
        response = out_dict['score_map']
        if self.use_hann:
            response = response * self.output_window

        pred_boxes = self.network.box_head.cal_bbox(response, out_dict['size_map'], out_dict['offset_map'])
        pred_boxes = pred_boxes.view(-1, 4)
        if not self.use_grid:
            # Baseline: Take the mean of all pred boxes as the final result
            pred_box = (pred_boxes.mean(
                dim=0) * self.params.search_size / resize_factor).tolist()  # (cx, cy, w, h) [0,1]
            # get the final box result
            self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)
        else:
            pred_box = pred_boxes.mean(dim=0, keepdim=True)  # (cxywh)
            search_whwh = torch.tensor([self.params.search_size, self.params.search_size, self.params.search_size, self.params.search_size], device=pred_box.device)

            pred_box = torch.cat([pred_box[:,:2]-pred_box[:,2:]/2, pred_box[:,:2]+pred_box[:,2:]/2], dim=-1)   # (xywh)
            unwraped_box = unwarp_bboxes(pred_box * search_whwh, grid[0], img_shape_ori)
            unwraped_box = torch.cat([(unwraped_box[:,2:]+unwraped_box[:,:2])/2, unwraped_box[:,2:]-unwraped_box[:,:2]], dim=-1).cpu()
            if self.debug:
                # only display top-k box
                feat_x = self.cfg.TEST.SEARCH.SIZE // self.cfg.MODEL.BACKBONE.STRIDE
                feat_y = self.cfg.TEST.SEARCH.SIZE // self.cfg.MODEL.BACKBONE.STRIDE
                feat_xyxy = torch.tensor([feat_x, feat_y, feat_x, feat_y])
                topk_score, topk_index = torch.topk(pred_score_map.squeeze().flatten(), 4)
                topk_index2d = torch.stack([topk_index // pred_score_map.shape[-1], topk_index % pred_score_map.shape[-1]], dim=1)
                topk_pred_boxes_raw = self.cal_box_from_coord(out_dict, topk_index2d.to(out_dict['score_map'].device), resize_factor, H , W, reduce='raw')
                topk_pred_boxes_raw_xyxy = torch.cat([topk_pred_boxes_raw[:,:2]-topk_pred_boxes_raw[:,2:]/2, topk_pred_boxes_raw[:,:2]+topk_pred_boxes_raw[:,2:]/2], dim=-1)
                unwraped_topk_pred_boxes_raw = unwarp_bboxes(topk_pred_boxes_raw_xyxy * search_whwh.cuda(), grid[0], img_shape_ori)
                full_grid = F.interpolate(grid.permute(0,3,1,2), scale_factor=resize_factor)

                # wrong gt_box to make program work
                gt_box = transform_image_to_crop(torch.tensor(info['gt_bbox']), torch.tensor(self.state), resize_factor, x_patch_h)
                pred_boxes_ori = unwraped_topk_pred_boxes_raw.cpu()
                pred_boxes_ori = torch.cat([(pred_boxes_ori[:,2:]+pred_boxes_ori[:,:2])/2, pred_boxes_ori[:,2:]-pred_boxes_ori[:,:2]], dim=-1)
                pred_boxes_ori = torch.stack([torch.tensor(clip_box(self.map_box_back_fullsize(pred_boxes_ori_single.tolist(), x_patch_h), H, W, margin=10))for pred_boxes_ori_single in pred_boxes_ori], dim=0)
            self.state = clip_box(self.map_box_back_fullsize(unwraped_box[0].tolist(), x_patch_h), H, W, margin=10)
##################################################################################################################################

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

        if self.save_all_boxes:
            '''save all predictions'''
            all_boxes = self.map_box_back_batch(pred_boxes * self.params.search_size / resize_factor, resize_factor)
            all_boxes_save = all_boxes.view(-1).tolist()  # (4N, )
            return {"target_bbox": self.state,
                    "all_boxes": all_boxes_save}
        else:
            return {"target_bbox": self.state}
    
    def compute_iou(self, box1, box2):
        """ Compute IoU between two boxes in (x, y, width, height) format.
        args:
            box1: list or tensor of format [x, y, width, height]
            box2: list or tensor of format [x, y, width, height]
        returns:
            iou: float - intersection over union value
        """
        box1 = torch.tensor(box1)
        box2 = torch.tensor(box2)

        # Convert (x, y, width, height) to (x1, y1, x2, y2)
        box1_x1y1 = box1[0:2]
        box1_x2y2 = box1[0:2] + box1[2:4]
        box2_x1y1 = box2[0:2]
        box2_x2y2 = box2[0:2] + box2[2:4]

        # Calculate intersection
        inter_x1 = torch.max(box1_x1y1[0], box2_x1y1[0])
        inter_y1 = torch.max(box1_x1y1[1], box2_x1y1[1])
        inter_x2 = torch.min(box1_x2y2[0], box2_x2y2[0])
        inter_y2 = torch.min(box1_x2y2[1], box2_x2y2[1])
        inter_area = torch.max(inter_x2 - inter_x1, torch.tensor(0.0)) * torch.max(inter_y2 - inter_y1, torch.tensor(0.0))

        # Calculate union
        box1_area = box1[2] * box1[3]
        box2_area = box2[2] * box2[3]
        union_area = box1_area + box2_area - inter_area

        # Compute IoU
        iou = inter_area / union_area
        return iou.item()

    

    def map_box_back(self, pred_box: list, resize_factor: float):
        cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]

    def map_box_back_batch(self, pred_box: torch.Tensor, resize_factor: float):
        cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box.unbind(-1) # (N,4) --> (N,)
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return torch.stack([cx_real - 0.5 * w, cy_real - 0.5 * h, w, h], dim=-1)
    
    def map_box_back_fullsize(self, pred_box: list, full_size: float):
        cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box
        half_side = 0.5 * full_size
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]

    def add_hook(self):
        conv_features, enc_attn_weights, dec_attn_weights = [], [], []

        for i in range(12):
            self.network.backbone.blocks[i].attn.register_forward_hook(
                # lambda self, input, output: enc_attn_weights.append(output[1])
                lambda self, input, output: enc_attn_weights.append(output)
            # 可以多注册几个
            )

        self.enc_attn_weights = enc_attn_weights

    def cal_box_from_coord(self, out_dict, coord,  resize_factor, H , W, reduce='mean'):
        """
        coord - (2) or (num_box, 2) dtype:long
        """
        pred_boxes= self.network.box_head.cal_bbox_from_idx(coord, out_dict['size_map'], out_dict['offset_map'])
        
        pred_boxes = pred_boxes.view(-1, 4)
        if reduce == 'mean':
            # Baseline: Take the mean of all pred boxes as the final result
            pred_box = (pred_boxes.mean(
                dim=0) * self.params.search_size / resize_factor).tolist()  # (cx, cy, w, h) [0,1]
            # get the final box result
            return clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)
        elif reduce == 'none':
            boxes = []            
            pred_boxes = (pred_boxes * self.params.search_size / resize_factor).tolist()
            for box in pred_boxes:
                boxes.append(torch.tensor(clip_box(self.map_box_back(box, resize_factor), H, W, margin=10)))
            return torch.stack(boxes)
        elif reduce == 'raw':
            return pred_boxes
        else:
            raise NotImplementedError

def get_tracker_class():
    return FocusTrack
