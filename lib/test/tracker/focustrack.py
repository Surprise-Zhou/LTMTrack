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
from torch.autograd import Variable
from lib.test.tracker.data_utils import Preprocessor
from lib.utils.box_ops import clip_box
from lib.utils.ce_utils import generate_mask_cond
from lib.train.data.grid_generator import unwarp_bboxes, unwarp_bboxes_batch, QPGrid
from lib.utils.box_ops import box_cxcywh_to_xywh
from lib.test.tracker.vis_utils import vis_attn_maps, vis_feature_maps, vis_attn_distance
import sys
sys.path.append('/media/ckc/nvmek/ubuntu18/DEIMv2')
from engine.core import YAMLConfig
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageFont


# sys.path.append('/media/ckc/nvmek/ubuntu18/ELGLT/ultralytics_main_04uav')
# from ultralytics_main_04uav.ultralytics import YOLO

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
            for loss_name, loss_weight in zip(self.cfg.TEST.SEARCH.GRID.GENERATOR.LOSS.NAMES,
                                              self.cfg.TEST.SEARCH.GRID.GENERATOR.LOSS.WEIGHTS):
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
        params.debug = False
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
        self.use_hann = True
        self.only_test_memory = False
        deimv2_resume = '/media/ckc/nvmek/ubuntu18/DEIMv2/outputs/deimv2_dinov3_x_coco/best_stg2.pth'
        deimv2_config = '/media/ckc/nvmek/ubuntu18/DEIMv2/configs/deimv2/deimv2_dinov3_x_coco.yml'
        cfg = YAMLConfig(deimv2_config, resume=deimv2_resume)

        if 'HGNetv2' in cfg.yaml_cfg:
            cfg.yaml_cfg['HGNetv2']['pretrained'] = False


        checkpoint = torch.load(deimv2_resume, map_location='cpu')
        if 'ema' in checkpoint:

            state = checkpoint['ema']['module']
        else:
            state = checkpoint['model']

        # Load train mode state and convert to deploy mode
        cfg.model.load_state_dict(state)

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = cfg.model.eval().cuda()
                self.postprocessor = cfg.postprocessor.eval().cuda()

            def forward(self, images, orig_target_sizes):
                outputs = self.model(images)
                outputs = self.postprocessor(outputs, orig_target_sizes)
                return outputs

        self.deimv2_model = Model()
        img_size = cfg.yaml_cfg["eval_spatial_size"]
        vit_backbone = cfg.yaml_cfg.get('DINOv3STAs', False)

        self.transforms = T.Compose([
            T.Resize(img_size),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            if vit_backbone else T.Lambda(lambda x: x)
        ])

        self.init_save = False

    def initialize(self, image, info: dict):
        # forward the template once
        state_updatenet = dict()
        z_patch_arr, resize_factor, z_amask_arr = sample_target(image, info['init_bbox'], self.params.template_factor,
                                                                output_sz=self.params.template_size)
        self.z_patch_arr = z_patch_arr
        template = self.preprocessor.process(z_patch_arr, z_amask_arr)
        # print(template.tensors.shape)
        with torch.no_grad():
            self.z_dict1 = template

        update_t = self.network.backbone.patch_embed(self.z_dict1.tensors)
        update_t += self.network.backbone.pos_embed_z
        state_updatenet['z_f_cur'] = update_t.cpu().data  # 当前检测特征图
        state_updatenet['z_f'] = update_t.cpu().data  # 累积的特征图
        state_updatenet['z_0'] = update_t.cpu().data  # 初始特征图
        state_updatenet['gt_f_cur'] = update_t.cpu().data  # gt框对应的特征图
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
        self.fisrt_search = True
        return state_updatenet

    def track(self, image, net, state_update, info: dict = None, high=0.68, low=0.83):
        if self.cfg.TRAIN.TRAIN_UPDATENET is True:

         if 'gt_pos' in state_update.keys() :
          gt_pos = state_update['gt_pos']
          gt_sz = state_update['gt_sz'] #wc_z = gt_sz[1]，hc_z = gt_sz[0]
          gt_bbox_ = [gt_pos[0] - (gt_sz[1] - 1) / 2, gt_pos[0] + (gt_sz[1] - 1) / 2,
                      gt_sz[1], gt_sz[0]]
          z_patch_arr, resize_factor, z_amask_arr = sample_target(image, gt_bbox_, self.params.template_factor,
                                                                  output_sz=self.params.template_size)

          template = self.preprocessor.process(z_patch_arr, z_amask_arr)
          gt_z_dict1= None
          with torch.no_grad():
              gt_z_dict1 = template
          g_t = self.network.backbone.patch_embed(gt_z_dict1.tensors)
          g_t += self.network.backbone.pos_embed_z

          state_update['gt_f_cur'] = g_t.cpu().data  # 当前帧gt框对应的特征模板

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
            img_tensor = torch.tensor(x_patch_arr, dtype=torch.float32).permute(2, 0, 1)[None, ...]
            x_patch_h, x_patch_w, _ = img_shape_ori
            saliency_box = torch.tensor(self.state, dtype=torch.float32)
            saliency_box[0] = x_patch_w / 2 - saliency_box[2] / 2
            saliency_box[1] = x_patch_h / 2 - saliency_box[3] / 2

            grid, saliency = self.search_grid_generator.forward(img_tensor.cuda(), img_metas,
                                                                saliency_box[None, None, :].cuda(), self.out_shape,
                                                                jitter=0, mode='center')
            x_patch_arr = F.grid_sample(img_tensor.cuda(), grid, align_corners=True)
            x_patch_arr = x_patch_arr.cpu()[0].permute(1, 2, 0).numpy()  # (256, 256, 3)

        search = self.preprocessor.process(x_patch_arr, x_amask_arr)  # 经过reshape的search

        with torch.no_grad():
            x_dict = search
            if self.cfg.TRAIN.TRAIN_UPDATENET is True:
                out_dict = self.network.forward(template=self.z_dict1.tensors, search=x_dict.tensors,
                                                use_update=False, training=False)
            else:
                if self.fisrt_search:
                    out_dict = self.network.forward(template=self.z_dict1.tensors, search=x_dict.tensors,
                                                    use_update=False, training=False)

                    self.fisrt_search = False
                else:

                  out_dict = self.network.forward(template=self.z_dict1.tensors, search=x_dict.tensors, use_update = self.cfg.TEST.USE_UPDATE, training=False)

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
            search_whwh = torch.tensor(
                [self.params.search_size, self.params.search_size, self.params.search_size, self.params.search_size],
                device=pred_box.device)

            pred_box = torch.cat([pred_box[:, :2] - pred_box[:, 2:] / 2, pred_box[:, :2] + pred_box[:, 2:] / 2],
                                 dim=-1)  # (xywh)
            unwraped_box = unwarp_bboxes(pred_box * search_whwh, grid[0], img_shape_ori)
            unwraped_box = torch.cat(
                [(unwraped_box[:, 2:] + unwraped_box[:, :2]) / 2, unwraped_box[:, 2:] - unwraped_box[:, :2]], dim=-1).cpu()
            if self.debug:
                # only display top-k box
                feat_x = self.cfg.TEST.SEARCH.SIZE // self.cfg.MODEL.BACKBONE.STRIDE
                feat_y = self.cfg.TEST.SEARCH.SIZE // self.cfg.MODEL.BACKBONE.STRIDE
                feat_xyxy = torch.tensor([feat_x, feat_y, feat_x, feat_y])
                topk_score, topk_index = torch.topk(pred_score_map.squeeze().flatten(), 4)
                topk_index2d = torch.stack([topk_index // pred_score_map.shape[-1], topk_index % pred_score_map.shape[-1]],
                                           dim=1)
                topk_pred_boxes_raw = self.cal_box_from_coord(out_dict, topk_index2d.to(out_dict['score_map'].device),
                                                              resize_factor, H, W, reduce='raw')
                topk_pred_boxes_raw_xyxy = torch.cat([topk_pred_boxes_raw[:, :2] - topk_pred_boxes_raw[:, 2:] / 2,
                                                      topk_pred_boxes_raw[:, :2] + topk_pred_boxes_raw[:, 2:] / 2], dim=-1)
                unwraped_topk_pred_boxes_raw = unwarp_bboxes(topk_pred_boxes_raw_xyxy * search_whwh.cuda(), grid[0],
                                                             img_shape_ori)
                full_grid = F.interpolate(grid.permute(0, 3, 1, 2), scale_factor=resize_factor)

                # wrong gt_box to make program work
                gt_box = transform_image_to_crop(torch.tensor(info['gt_bbox']), torch.tensor(self.state), resize_factor,
                                                 x_patch_h)
                pred_boxes_ori = unwraped_topk_pred_boxes_raw.cpu()
                pred_boxes_ori = torch.cat(
                    [(pred_boxes_ori[:, 2:] + pred_boxes_ori[:, :2]) / 2, pred_boxes_ori[:, 2:] - pred_boxes_ori[:, :2]],
                    dim=-1)
                pred_boxes_ori = torch.stack([torch.tensor(
                    clip_box(self.map_box_back_fullsize(pred_boxes_ori_single.tolist(), x_patch_h), H, W, margin=10)) for
                                              pred_boxes_ori_single in pred_boxes_ori], dim=0)
            self.state = clip_box(self.map_box_back_fullsize(unwraped_box[0].tolist(), x_patch_h), H, W, margin=10)
        ############################################################## deimv2 ####################################################################
        best_score = pred_score_map.max()
        if best_score < low and not self.only_test_memory:  # and 1 for debug

            img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            im_pil = Image.fromarray(img_rgb)  # 要求 img_rgb 是 uint8, shape (H, W, C)

            # 4. 后续代码保持不变

            w, h = im_pil.size

            orig_size = torch.tensor([[w, h]]).cuda()

            im_data = self.transforms(im_pil).unsqueeze(0).cuda()

            deimv2_output = self.deimv2_model(im_data, orig_size)
            labels, boxes, scores = deimv2_output[0]['labels'], deimv2_output[0]['boxes'], deimv2_output[0]['scores']

            # 2. 在有效框中找置信度最高的
            if len(boxes) > 0:
                valid_scores = scores

                best_idx_in_valid = torch.argmax(valid_scores)  # 如果是 numpy，用 np.argmax

                # 4. 提取最高分的 box 和 score

                best_box = boxes[best_idx_in_valid].cpu().detach().numpy()  # shape: (4,)

                best_score = valid_scores[best_idx_in_valid].item()

                if best_score > high:
                    box = [best_box[0], best_box[1], best_box[2] - best_box[0], best_box[3] - best_box[1]]
                    self.state = box
                    print(f"[DEIMV2 Rescue] Success! Using DEIMV2 box with score {best_score}")
            else:
                print("[DEIMV2 Rescue] No detections – falling back to original tracking result.")

        # print(" pred_score_map.max():", pred_score_map.max())
        if self.cfg.TEST.USE_REGION_ADJUST:
            self.flag = F.softmax(out_dict['logits'].cpu(), dim=1)[0][-1].item()
            if self.flag < self.T_logits:
                if pred_score_map.max() < self.T_score:
                    self.use_hann = False
                    self.search_factor = self.search_factor + self.step
                    if self.search_factor > self.max_search_area_factor:
                        self.search_factor = self.max_search_area_factor
                else:
                    self.search_factor = self.base_factor
                    self.use_hann = True
            else:
                self.search_factor = self.base_factor
                self.use_hann = True

        if self.debug:
            if not self.use_visdom:
                # green for gt
                image_BGR = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

                x2, y2, w2, h2 = info['gt_bbox'].tolist()
                cv2.rectangle(image_BGR, (int(x2), int(y2)), (int(x2 + w2), int(y2 + h2)), color=(0, 255, 0), thickness=2)

                # red for base
                x3, y3, w3, h3 = PRED_BB[self.frame_id]
                cv2.rectangle(image_BGR, (int(x3), int(y3)), (int(x3 + w3), int(y3 + h3)), color=(0, 0, 255), thickness=2)

                # blue for pred
                x1, y1, w1, h1 = self.state
                cv2.rectangle(image_BGR, (int(x1), int(y1)), (int(x1 + w1), int(y1 + h1)), color=(255, 0, 0), thickness=2)

                cv2.putText(image_BGR, 'GroundTruth', (10, 500), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(image_BGR, 'FocusTrack', (250, 500), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                cv2.putText(image_BGR, 'Base', (510, 500), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                save_path = os.path.join(self.save_dir, "%04d.jpg" % self.frame_id)
                cv2.imwrite(save_path, image_BGR)

            else:
                self.visdom.register((image, info['gt_bbox'].tolist(), self.state, PRED_BB[self.frame_id],
                                      self.frame_id, self.search_factor, self.flag), 'Tracking', 1, 'Tracking')

                self.visdom.register(torch.from_numpy(x_patch_arr).permute(2, 0, 1), 'image', 1, 'search_region')
                self.visdom.register(torch.from_numpy(self.z_patch_arr).permute(2, 0, 1), 'image', 1, 'template')
                self.visdom.register(pred_score_map.view(self.feat_sz, self.feat_sz), 'heatmap', 1, 'score_map')
                self.visdom.register((pred_score_map * self.output_window).view(self.feat_sz, self.feat_sz), 'heatmap', 1,
                                     'score_map_hann')
                self.visdom.register(response.view(self.feat_sz, self.feat_sz), 'heatmap', 1, 'response')
                # self.visdom.register((image, self.state, *pred_boxes_ori[~((pred_boxes_ori == torch.tensor(self.state)).all(1))]), 'Tracking', 1, 'Tracking')

                if 'removed_indexes_s' in out_dict and out_dict['removed_indexes_s']:
                    removed_indexes_s = out_dict['removed_indexes_s']
                    removed_indexes_s = [removed_indexes_s_i.cpu().numpy() for removed_indexes_s_i in removed_indexes_s]
                    masked_search = gen_visualization(x_patch_arr, removed_indexes_s)
                    self.visdom.register(torch.from_numpy(masked_search).permute(2, 0, 1), 'image', 1, 'masked_search')

                if self.use_grid:
                    x_patch_arr_ori = img_tensor[0].permute(1, 2, 0).numpy()
                    x_patch_arr_resize = cv2.resize(x_patch_arr_ori, (self.params.search_size, self.params.search_size))
                    self.visdom.register(torch.from_numpy(x_patch_arr_resize).permute(2, 0, 1), 'image', 1,
                                         'resized_search')

                while self.pause_mode:
                    if self.step:
                        self.step = False
                        break

                if 'full_mask' in out_dict:
                    search_size = self.cfg.DATA.SEARCH.SIZE * self.cfg.DATA.SEARCH.SIZE
                    search_mask = out_dict['full_mask'][:, -search_size:]
                    if search_mask.dim() == 2:
                        n, hw = search_mask.size()
                        search_mask = search_mask.reshape(n, self.cfg.DATA.SEARCH.SIZE, self.cfg.DATA.SEARCH.SIZE)

                    mask = search_mask.permute(1, 2, 0).cpu().numpy()

                    heatmap = cv2.applyColorMap(np.uint8(mask * 255), cv2.COLORMAP_JET)
                    x_patch = x_patch_arr
                    alpha = 0.3
                    overlay = cv2.addWeighted(x_patch, 1 - alpha, heatmap, alpha, 0)
                    show_box = box_cxcywh_to_xywh(torch.tensor(pred_boxes.mean(dim=0))) * self.cfg.TEST.SEARCH.SIZE
                    cv2.rectangle(overlay,
                                  (int(show_box[0]), int(show_box[1])),
                                  (int(show_box[0] + show_box[2]), int(show_box[1] + show_box[3])), (255, 0, 0), 2)
                    self.visdom.register(torch.from_numpy(overlay).permute(2, 0, 1), 'image', 1, 'full_mask')

                    self.visdom.register(out_dict['feat_mask'].view(self.feat_sz, self.feat_sz), 'heatmap', 1, 'feat_mask')
        outputs = [int(s) for s in self.state]
        if self.cfg.TEST.USE_UPDATE is True :

            pred_bbox = [outputs[0], outputs[1], outputs[2], outputs[3]]
            z_patch_arr, resize_factor, z_amask_arr = sample_target(image, pred_bbox, self.params.template_factor,
                                                                    output_sz=self.params.template_size)

            template = self.preprocessor.process(z_patch_arr, z_amask_arr)
            update_t = None
            with torch.no_grad():
                update_t = template
            update_t = self.network.backbone.patch_embed(update_t.tensors)
            update_t += self.network.backbone.pos_embed_z
            self.update_template(update_t,net,state_update)
            # state = self.model.update_template(temp=Variable(z_crop).cuda(), net=net, state=state)
        state_update['target_pos'] = [outputs[0]+outputs[2]/2, outputs[1]+outputs[3]/2]
        state_update['target_sz'] = [outputs[2], outputs[3]]

        if self.save_all_boxes:
            '''save all predictions'''
            all_boxes = self.map_box_back_batch(pred_boxes * self.params.search_size / resize_factor, resize_factor)
            all_boxes_save = all_boxes.view(-1).tolist()  # (4N, )
            return {"target_bbox": self.state,
                    "all_boxes": all_boxes_save}
        else:
            return {"target_bbox": self.state},state_update

    def update_template(self, z_f, net, state_update):

        # 模板更新方式1-Linear
        if net == '':
            zLR = 0.0 # SiamFC默认的更新频率0.0102
            temp_zf_ = (1 - zLR) * Variable(state_update['z_f']).cuda() + zLR * z_f  # 累积模板
            #temp = np.concatenate((init, pre, cur), axis=1)
            #pass
        #模板更新方式2-UpdateNet
        else:

          temp_ = torch.cat((Variable(state_update['z_0']).cuda(), Variable(state_update['z_f']).cuda(), z_f), 2)

            # #torch.Size([1, 768, 6, 6]) torch.Size([1, 256, 6, 6])
          init_inp = Variable(state_update['z_0']).cuda()

          temp_zf_ = net(temp_, init_inp)
          if self.cfg.TRAIN.TRAIN_UPDATENET is False:
             self.z_dict1.tensors = temp_zf_
        state_update['z_f'] = temp_zf_.cpu().data  # 累积模板
        state_update['z_f_cur'] = z_f.cpu().data  # 当前检测模板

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
        cx, cy, w, h = pred_box.unbind(-1)  # (N,4) --> (N,)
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


    def cal_box_from_coord(self, out_dict, coord, resize_factor, H, W, reduce='mean'):
        """
        coord - (2) or (num_box, 2) dtype:long
        """
        pred_boxes = self.network.box_head.cal_bbox_from_idx(coord, out_dict['size_map'], out_dict['offset_map'])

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
