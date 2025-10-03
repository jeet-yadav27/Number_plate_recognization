import cv2
import random
import colorsys
import numpy as np
import tensorflow as tf
from Core.config import cfg

def read_class_names(class_file_name):
    '''Loads class names from a file'''
    names = {}
    with open(class_file_name, 'r') as data:
        for ID, name in enumerate(data):
            names[ID] = name.strip()
    return names

def get_anchors(anchors_path, tiny=False):
    '''Loads anchors from a file'''
    with open(anchors_path) as f:
        anchors = f.readline()
    anchors = np.array(anchors.split(','), dtype=np.float32)
    return anchors.reshape((2, 3, 2) if tiny else (3, 3, 2))

def image_preprocess(image, target_size):
    ih, iw = target_size
    h, w, _ = image.shape
    scale = min(iw / w, ih / h)
    nw, nh = int(scale * w), int(scale * h)
    image_resized = cv2.resize(image, (nw, nh))
    image_paded = np.full((ih, iw, 3), 128.0)
    dw, dh = (iw - nw) // 2, (ih - nh) // 2
    image_paded[dh:dh+nh, dw:dw+nw, :] = image_resized
    return image_paded / 255.0

def load_weights(model, weights_file):
    with open(weights_file, 'rb') as wf:
        major, minor, revision, seen, _ = np.fromfile(wf, dtype=np.int32, count=5)
        j = 0
        for i in range(110):
            conv_name = f'conv2d_{i}' if i > 0 else 'conv2d'
            bn_name = f'batch_normalization_{j}' if j > 0 else 'batch_normalization'
            conv_layer = model.get_layer(conv_name)
            filters = conv_layer.filters
            k_size = conv_layer.kernel_size[0]
            in_dim = conv_layer.input_shape[-1]
            conv_shape = (filters, in_dim, k_size, k_size)
            conv_weights = np.fromfile(wf, dtype=np.float32, count=np.product(conv_shape))
            conv_weights = conv_weights.reshape(conv_shape).transpose([2, 3, 1, 0])
            if i not in [93, 101, 109]:
                bn_weights = np.fromfile(wf, dtype=np.float32, count=4 * filters)
                bn_weights = bn_weights.reshape((4, filters))[[1, 0, 2, 3]]
                bn_layer = model.get_layer(bn_name)
                conv_layer.set_weights([conv_weights])
                bn_layer.set_weights(bn_weights)
                j += 1
            else:
                conv_bias = np.fromfile(wf, dtype=np.float32, count=filters)
                conv_layer.set_weights([conv_weights, conv_bias])
        assert wf.read() == b'', 'Failed to read all weights'

def draw_bbox(image, bboxes, classes=None, show_label=True):
    if classes is None:
        classes = read_class_names(cfg.YOLO.CLASSES)
    num_classes = len(classes)
    image_h, image_w, _ = image.shape
    hsv_tuples = [(1.0 * x / num_classes, 1., 1.) for x in range(num_classes)]
    colors = [tuple(int(c * 255) for c in colorsys.hsv_to_rgb(*x)) for x in hsv_tuples]
    random.seed(0)
    random.shuffle(colors)
    random.seed(None)

    for bbox in bboxes:
        coor = np.array(bbox[:4], dtype=np.int32)
        score = bbox[4]
        class_ind = int(bbox[5])
        bbox_color = colors[class_ind]
        bbox_thick = int(0.6 * (image_h + image_w) / 600)
        c1, c2 = tuple(coor[:2]), tuple(coor[2:4])
        cv2.rectangle(image, c1, c2, bbox_color, bbox_thick)
        if show_label:
            label = f'{classes[class_ind]}: {score:.2f}'
            t_size = cv2.getTextSize(label, 0, 0.5, bbox_thick // 2)[0]
            cv2.rectangle(image, c1, (c1[0] + t_size[0], c1[1] - t_size[1] - 3), bbox_color, -1)
            cv2.putText(image, label, (c1[0], c1[1] - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), bbox_thick // 2, lineType=cv2.LINE_AA)
    return image

def bboxes_iou(boxes1, boxes2):
    boxes1 = np.array(boxes1)
    boxes2 = np.array(boxes2)
    area1 = (boxes1[..., 2] - boxes1[..., 0]) * (boxes1[..., 3] - boxes1[..., 1])
    area2 = (boxes2[..., 2] - boxes2[..., 0]) * (boxes2[..., 3] - boxes2[..., 1])
    left_up = np.maximum(boxes1[..., :2], boxes2[..., :2])
    right_down = np.minimum(boxes1[..., 2:], boxes2[..., 2:])
    inter = np.maximum(right_down - left_up, 0.0)
    inter_area = inter[..., 0] * inter[..., 1]
    union_area = area1 + area2 - inter_area
    return np.maximum(inter_area / union_area, np.finfo(np.float32).eps)

def nms(bboxes, iou_threshold, sigma=0.3, method='nms'):
    best_bboxes = []
    for cls in set(bboxes[:, 5]):
        cls_mask = bboxes[:, 5] == cls
        cls_bboxes = bboxes[cls_mask]
        while len(cls_bboxes) > 0:
            max_ind = np.argmax(cls_bboxes[:, 4])
            best_bbox = cls_bboxes[max_ind]
            best_bboxes.append(best_bbox)
            cls_bboxes = np.concatenate([cls_bboxes[:max_ind], cls_bboxes[max_ind+1:]])
            iou = bboxes_iou(best_bbox[np.newaxis, :4], cls_bboxes[:, :4])
            if method == 'nms':
                weight = (iou <= iou_threshold).astype(np.float32)
            else:
                weight = np.exp(-(iou ** 2) / sigma)
            cls_bboxes[:, 4] *= weight
            cls_bboxes = cls_bboxes[cls_bboxes[:, 4] > 0]
    return best_bboxes

def postprocess_bbbox(pred_bbox, ANCHORS, STRIDES, XYSCALE=[1, 1, 1]):
    for i, pred in enumerate(pred_bbox):
        output_size = pred.shape[1]
        conv_raw_dxdy = pred[..., 0:2]
        conv_raw_dwdh = pred[..., 2:4]
        xy_grid = np.meshgrid(np.arange(output_size), np.arange(output_size))
        xy_grid = np.stack(xy_grid, axis=-1)[..., np.newaxis, :]
        xy_grid = np.tile(xy_grid[np.newaxis, ...], [1, 1, 1, 3, 1]).astype(np.float32)
        pred_xy = ((tf.sigmoid(conv_raw_dxdy) * XYSCALE[i]) - 0.5 * (XYSCALE[i] - 1) + xy_grid) * STRIDES[i]
        pred_wh = tf.exp(conv_raw_dwdh) * ANCHORS[i]
        pred[..., 0:4] = tf.concat([pred_xy, pred_wh], axis=-1)
    pred_bbox = [tf.reshape(x, (-1, tf.shape(x)[-1])) for x in pred_bbox]
    return tf.concat(pred_bbox, axis=0)

def postprocess_boxes(pred_bbox, org_img_shape, input_size, score_threshold):
    valid_scale = [0, np.inf]
    pred_bbox = np.array(pred_bbox)

    pred_xywh = pred_bbox[:, 0:4]
    pred_conf = pred_bbox[:, 4]
    pred_prob = pred_bbox[:, 5:]

    # (1) Convert (x, y, w, h) → (xmin, ymin, xmax, ymax)
    pred_coor = np.concatenate([
        pred_xywh[:, :2] - pred_xywh[:, 2:] * 0.5,
        pred_xywh[:, :2] + pred_xywh[:, 2:] * 0.5
    ], axis=-1)

    # (2) Adjust coordinates to original image scale
    org_h, org_w = org_img_shape
    resize_ratio = min(input_size / org_w, input_size / org_h)
    dw = (input_size - resize_ratio * org_w) / 2
    dh = (input_size - resize_ratio * org_h) / 2

    pred_coor[:, 0::2] = (pred_coor[:, 0::2] - dw) / resize_ratio
    pred_coor[:, 1::2] = (pred_coor[:, 1::2] - dh) / resize_ratio

    # (3) Clip boxes to image boundaries
    pred_coor = np.concatenate([
        np.maximum(pred_coor[:, :2], [0, 0]),
        np.minimum(pred_coor[:, 2:], [org_w - 1, org_h - 1])
    ], axis=-1)

    # (4) Remove invalid boxes
    invalid_mask = np.logical_or(
        pred_coor[:, 0] > pred_coor[:, 2],
        pred_coor[:, 1] > pred_coor[:, 3]
    )
    pred_coor[invalid_mask] = 0

    # (5) Filter by box scale
    bboxes_scale = np.sqrt(np.prod(pred_coor[:, 2:4] - pred_coor[:, 0:2], axis=-1))
    scale_mask = np.logical_and(valid_scale[0] < bboxes_scale, bboxes_scale < valid_scale[1])

    # (6) Filter by score threshold
    classes = np.argmax(pred_prob, axis=-1)
    scores = pred_conf * pred_prob[np.arange(len(pred_coor)), classes]
    score_mask = scores > score_threshold

    # (7) Final mask and output
    mask = np.logical_and(scale_mask, score_mask)
    coors = pred_coor[mask]
    scores = scores[mask]
    classes = classes[mask]

    return np.concatenate([
        coors,
        scores[:, np.newaxis],
        classes[:, np.newaxis]
    ], axis=-1)